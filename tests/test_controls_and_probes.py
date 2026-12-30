"""CPU unit tests for PhonoCode Worktree 4: controls & read-only mechanistic probes."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from baselines.random_edit_control import (
    IMMUTABLE_FILES,
    generate_random_edit_control,
    main as random_control_main,
)
from probes.inspect_s3gen import inspect_s3gen
from probes.inspect_t3 import (
    analyze_tokenizer_bpe,
    compute_module_checksum,
    inspect_t3,
    main as inspect_t3_main,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_mock_base_checkpoint(base_dir: Path) -> dict[str, str]:
    """Create a tiny 5-file monolingual Chatterbox-shaped checkpoint directory."""
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    t3_tensors = {
        "layers.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.float32),
        "layers.0.mlp.down_proj.weight": torch.randn(16, 32, dtype=torch.float32),
        "layers.1.mlp.up_proj.weight": torch.randn(32, 16, dtype=torch.float32),
    }
    s3gen_tensors = {
        "flow.blocks.0.conv.weight": torch.randn(8, 8, 3, dtype=torch.float32),
        "decoder.resblocks.0.weight": torch.randn(8, 8, dtype=torch.float32),
    }
    ve_tensors = {
        "encoder.proj.weight": torch.randn(8, 8, dtype=torch.float32),
    }

    save_file(t3_tensors, str(base_dir / "t3_cfg.safetensors"))
    save_file(s3gen_tensors, str(base_dir / "s3gen.safetensors"))
    save_file(ve_tensors, str(base_dir / "ve.safetensors"))
    (base_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "<unk>": 1}, "merges": []}}),
        encoding="utf-8",
    )
    torch.save({"t3": torch.zeros(4), "gen": torch.ones(4)}, base_dir / "conds.pt")

    return {fname: _sha256_file(base_dir / fname) for fname in IMMUTABLE_FILES}


# ---------------------------------------------------------------------------
# 1. baselines/random_edit_control.py tests
# ---------------------------------------------------------------------------


def test_random_edit_control_dense_and_sparse_matched_norm_and_immutables(tmp_path: Path) -> None:
    base_dir = tmp_path / "mock_base"
    out_dir = tmp_path / "control_out"
    immutable_hashes = _create_mock_base_checkpoint(base_dir)

    # Mix dense (all 256 params) and sparse (k=37 out of 512, k=19 out of 192) across T3 + S3Gen
    metadata = {
        "layer_norms": {
            "t3_cfg.safetensors": {
                "layers.0.self_attn.q_proj.weight": {
                    "changed_params": 256,
                    "l2_norm": 0.42,
                },
                "layers.0.mlp.down_proj.weight": {
                    "changed_params": 37,
                    "l2_norm": 0.125,
                },
            },
            "s3gen.safetensors": {
                "flow.blocks.0.conv.weight": {
                    "changed_params": 19,
                    "l2_norm": 0.08,
                }
            },
        }
    }
    meta_path = tmp_path / "edit_metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    result = generate_random_edit_control(
        edit_metadata=meta_path,
        base_dir=base_dir,
        output_dir=out_dir,
        seed=2025,
    )

    assert result["control_type"] == "matched_random_gaussian"
    assert result["seed"] == 2025
    assert (out_dir / "control_metadata.json").is_file()

    # Immutable files must be byte-for-byte untouched
    for fname, expected_sha in immutable_hashes.items():
        copied = out_dir / fname
        assert copied.is_file()
        assert _sha256_file(copied) == expected_sha

    # Check T3 tensors
    base_t3 = load_file(str(base_dir / "t3_cfg.safetensors"))
    ctrl_t3 = load_file(str(out_dir / "t3_cfg.safetensors"))

    # Dense target
    diff_q = (ctrl_t3["layers.0.self_attn.q_proj.weight"] - base_t3["layers.0.self_attn.q_proj.weight"]).to(torch.float64)
    assert int((diff_q != 0).sum().item()) == 256
    assert math.isclose(float(torch.linalg.vector_norm(diff_q).item()), 0.42, rel_tol=1e-4)

    # Sparse target
    diff_down = (ctrl_t3["layers.0.mlp.down_proj.weight"] - base_t3["layers.0.mlp.down_proj.weight"]).to(torch.float64)
    assert int((diff_down != 0).sum().item()) == 37
    assert math.isclose(float(torch.linalg.vector_norm(diff_down).item()), 0.125, rel_tol=1e-4)

    # Untargeted tensor inside edited file must remain bit-exact
    assert torch.equal(ctrl_t3["layers.1.mlp.up_proj.weight"], base_t3["layers.1.mlp.up_proj.weight"])

    # Check S3Gen sparse target and untouched decoder tensor
    base_s3 = load_file(str(base_dir / "s3gen.safetensors"))
    ctrl_s3 = load_file(str(out_dir / "s3gen.safetensors"))
    diff_flow = (ctrl_s3["flow.blocks.0.conv.weight"] - base_s3["flow.blocks.0.conv.weight"]).to(torch.float64)
    assert int((diff_flow != 0).sum().item()) == 19
    assert math.isclose(float(torch.linalg.vector_norm(diff_flow).item()), 0.08, rel_tol=1e-4)
    assert torch.equal(ctrl_s3["decoder.resblocks.0.weight"], base_s3["decoder.resblocks.0.weight"])

    # Metadata summary matches targets
    assert result["summary"]["total_target_changed_params"] == 256 + 37 + 19
    assert result["summary"]["total_achieved_changed_params"] == 256 + 37 + 19
    assert result["summary"]["max_relative_l2_error"] <= 1e-5


def test_random_edit_control_seed_reproducibility_and_list_schema_and_cli(tmp_path: Path) -> None:
    base_dir = tmp_path / "mock_base"
    _create_mock_base_checkpoint(base_dir)

    # List schema with unqualified layer name auto-resolved
    metadata = {
        "layers": [
            {
                "name": "layers.0.mlp.down_proj.weight",
                "changed_params": 25,
                "l2_norm": 0.25,
            }
        ]
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    out_a = tmp_path / "out_seed_1337_a"
    out_b = tmp_path / "out_seed_1337_b"
    out_c = tmp_path / "out_seed_9999"

    rc = random_control_main(
        [
            "--metadata",
            str(meta_path),
            "--base-dir",
            str(base_dir),
            "--output-dir",
            str(out_a),
            "--seed",
            "1337",
        ]
    )
    assert rc == 0
    generate_random_edit_control(meta_path, base_dir, out_b, seed=1337)
    generate_random_edit_control(meta_path, base_dir, out_c, seed=9999)

    t3_a = load_file(str(out_a / "t3_cfg.safetensors"))["layers.0.mlp.down_proj.weight"]
    t3_b = load_file(str(out_b / "t3_cfg.safetensors"))["layers.0.mlp.down_proj.weight"]
    t3_c = load_file(str(out_c / "t3_cfg.safetensors"))["layers.0.mlp.down_proj.weight"]

    assert torch.equal(t3_a, t3_b)
    assert not torch.equal(t3_a, t3_c)

    # Unedited s3gen.safetensors copied byte-exact
    assert _sha256_file(base_dir / "s3gen.safetensors") == _sha256_file(out_a / "s3gen.safetensors")


def test_random_edit_control_refuses_protected_and_multilingual_paths(tmp_path: Path) -> None:
    base_dir = tmp_path / "mock_base"
    _create_mock_base_checkpoint(base_dir)

    valid_meta = {
        "layer_norms": {
            "t3_cfg.safetensors::layers.0.mlp.down_proj.weight": {
                "changed_params": 10,
                "l2_norm": 0.1,
            }
        }
    }

    with pytest.raises(ValueError, match="in place"):
        generate_random_edit_control(valid_meta, base_dir, base_dir, seed=1)

    with pytest.raises(ValueError, match="phonocode_frozen"):
        generate_random_edit_control(
            valid_meta, base_dir, tmp_path / "phonocode_frozen" / "bad_out", seed=1
        )

    multilingual_meta = {
        "layer_norms": {
            "t3_23lang.safetensors": {
                "layers.0.mlp.down_proj.weight": {"changed_params": 10, "l2_norm": 0.1}
            }
        }
    }
    with pytest.raises(ValueError, match="Multilingual"):
        generate_random_edit_control(
            multilingual_meta, base_dir, tmp_path / "bad_mtl_out", seed=1
        )


# ---------------------------------------------------------------------------
# 2. baselines/lora_ceiling.py tests
# ---------------------------------------------------------------------------


def test_lora_ceiling_flags_guards_and_smoke_test(tmp_path: Path) -> None:
    # Ensure importing `baselines` does NOT eagerly import lora_ceiling
    import baselines

    assert "baselines.lora_ceiling" not in sys.modules
    assert not hasattr(baselines, "lora_ceiling")

    import baselines.lora_ceiling as lora_ceiling

    assert lora_ceiling.IS_GRADIENT_BASELINE_ONLY is True
    assert lora_ceiling.NON_WSP_CEILING is True

    # Validate manifest loader schema & held-out air-gap guard
    good_manifest = tmp_path / "train.jsonl"
    good_manifest.write_text(
        json.dumps({"audio_path": "/scratch/train/a.wav", "text": "namaste dosto"}) + "\n",
        encoding="utf-8",
    )
    recs = lora_ceiling.load_train_manifest(good_manifest)
    assert len(recs) == 1 and recs[0]["text"] == "namaste dosto"

    bad_manifest = tmp_path / "heldout.jsonl"
    bad_manifest.write_text(
        json.dumps({"audio_path": "/home/u/phonocode_heldout/x.wav", "text": "nope"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="phonocode_heldout"):
        lora_ceiling.load_train_manifest(bad_manifest)

    # Must refuse writing to phonocode_frozen or chatterbox_base
    with pytest.raises(ValueError, match="phonocode_frozen"):
        lora_ceiling.validate_output_dir(tmp_path / "phonocode_frozen" / "lora_out")

    with pytest.raises(ValueError, match="chatterbox_base"):
        lora_ceiling.run_lora_ceiling(
            train_manifest=None,
            output_dir=tmp_path / "chatterbox_base" / "lora_out",
            smoke_test=True,
        )

    # Run --smoke-test via CLI entrypoint and verify T3-only LoRA updates & S3Gen bit-exactness
    out_dir = tmp_path / "lora_smoke_out"
    with pytest.warns(UserWarning, match="IS_GRADIENT_BASELINE_ONLY"):
        rc = lora_ceiling.main(
            [
                "--output-dir",
                str(out_dir),
                "--rank",
                "4",
                "--alpha",
                "8.0",
                "--steps",
                "4",
                "--lr",
                "0.02",
                "--smoke-test",
            ]
        )
    assert rc == 0

    report_path = out_dir / "lora_ceiling_report.json"
    adapter_path = out_dir / "t3_lora_adapters.safetensors"
    assert report_path.is_file()
    assert adapter_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["IS_GRADIENT_BASELINE_ONLY"] is True
    assert report["NON_WSP_CEILING"] is True
    assert report["frozen_checks"]["s3gen"]["bit_exact"] is True
    assert report["frozen_checks"]["voice_encoder"]["bit_exact"] is True
    assert report["frozen_checks"]["t3_base"]["bit_exact"] is True
    assert report["updated_lora_tensors"] > 0
    assert len(report["params_with_nonzero_grad"]) > 0
    assert all(
        name.startswith("t3.") and "lora_" in name.lower()
        for name in report["params_with_nonzero_grad"]
    )

    adapters = load_file(str(adapter_path))
    assert len(adapters) > 0
    assert all(k.startswith("t3.") and "lora_" in k.lower() for k in adapters)


# ---------------------------------------------------------------------------
# 3. probes/inspect_t3.py tests
# ---------------------------------------------------------------------------


def _write_mock_tokenizer_json(path: Path) -> Path:
    vocab = {
        "<unk>": 0,
        "<0xC3>": 1,
        "<0xA9>": 2,
        "h": 3,
        "e": 4,
        "l": 5,
        "o": 6,
        "w": 7,
        "r": 8,
        "d": 9,
        "n": 10,
        "a": 11,
        "m": 12,
        "s": 13,
        "t": 14,
        "k": 15,
        "i": 16,
        "he": 17,
        "ll": 18,
        "hello": 19,
        "wo": 20,
        "rl": 21,
        "world": 22,
        "na": 23,
        "ma": 24,
        "st": 25,
    }
    merges = [
        "h e",
        "l l",
        "he ll",
        "w o",
        "r l",
        "n a",
        "m a",
        "s t",
    ]
    payload = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": True,
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": [{"id": 0, "content": "<unk>", "special": True}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class _TinyAttention(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        weights = torch.softmax(scores, dim=-1)
        out = self.o_proj(torch.matmul(weights, v))
        return out, weights


class _TinyFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyT3Block(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = _TinyAttention(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = _TinyFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _TinyT3Model(nn.Module):
    def __init__(self, vocab_size: int = 32, d_model: int = 16, d_ff: int = 32, n_layers: int = 3) -> None:
        super().__init__()
        self.text_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyT3Block(d_model, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        h = self.text_emb(token_ids)
        for blk in self.layers:
            h = blk(h)
        return self.lm_head(self.final_norm(h))


def test_inspect_t3_bpe_and_hooks_and_bit_exact_non_mutation(tmp_path: Path) -> None:
    tok_path = _write_mock_tokenizer_json(tmp_path / "tokenizer.json")

    # Test BPE analysis directly (including byte-fallback character 'é' and unknown 'z')
    bpe = analyze_tokenizer_bpe(
        tokenizer_path=tok_path,
        hindi_words=["namaste", "namasté", "z"],
        english_words=["hello", "world"],
    )
    assert bpe["english"]["word_count"] == 2
    assert bpe["english"]["total_tokens"] == 2
    assert bpe["english"]["subword_fragmentation_rate"] == 0.0
    assert bpe["romanized_hindi"]["total_tokens"] > bpe["english"]["total_tokens"]
    assert bpe["romanized_hindi"]["subword_fragmentation_rate"] > 0.0
    assert bpe["romanized_hindi"]["byte_token_rate"] > 0.0
    assert bpe["romanized_hindi"]["unknown_token_rate"] > 0.0
    assert bpe["comparison"]["hindi_to_english_fertility_ratio"] > 1.0

    # Test forward hooks + contrast pairs + cache + bit-exact non-mutation
    torch.manual_seed(7)
    model = _TinyT3Model(vocab_size=32, d_model=16, d_ff=32, n_layers=3)
    before_checksum = compute_module_checksum(model)

    out_dir = tmp_path / "t3_probe_out"
    contrast_pairs = [
        {"id": "english_vs_hindi", "a": "hello world", "b": "namaste"},
        {"id": "token_id_pair", "a_ids": [3, 4, 5, 6], "b_ids": [10, 11, 12, 13]},
    ]
    summary = inspect_t3(
        model=model,
        tokenizer_path=tok_path,
        hindi_words=["namaste", "namasté"],
        english_words=["hello", "world"],
        contrast_pairs=contrast_pairs,
        output_dir=out_dir,
        cache_format="npz",
    )

    after_checksum = compute_module_checksum(model)
    assert before_checksum == after_checksum
    assert summary["bit_exact_verified"] is True
    assert summary["checksum_before"] == before_checksum
    assert summary["checksum_after"] == after_checksum
    assert summary["num_blocks"] == 3
    assert len(summary["layers"]) == 3

    for layer in summary["layers"]:
        assert layer["attn_submodule"] == "self_attn"
        assert layer["ffn_submodule"] == "mlp"
        assert layer["attn_l2_norm"] > 0.0
        assert layer["ffn_l2_norm"] > 0.0
        assert layer["block_l2_norm"] > 0.0
        assert -1.0001 <= layer["attn_ffn_cosine"] <= 1.0001
        assert layer["contrast_attn_diff_l2"] > 0.0
        assert layer["contrast_ffn_diff_l2"] > 0.0
        assert layer["contrast_block_diff_l2"] > 0.0

    # Verify hooks were completely removed after probing
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0

    # Verify saved cache and JSON summary
    assert (out_dir / "t3_probe_summary.json").is_file()
    cache_file = out_dir / "t3_probe_cache.npz"
    assert cache_file.is_file()
    npz = np.load(cache_file)
    assert "token_embedding_weight" in npz.files
    assert npz["token_embedding_weight"].shape == (32, 16)
    assert "pair_0_layer_0_attn_diff" in npz.files

    # Also verify standalone CLI tokenizer-only mode
    cli_out = tmp_path / "t3_cli_out"
    rc = inspect_t3_main(
        ["--tokenizer-path", str(tok_path), "--output-dir", str(cli_out)]
    )
    assert rc == 0
    assert (cli_out / "t3_probe_summary.json").is_file()


# ---------------------------------------------------------------------------
# 4. probes/inspect_s3gen.py tests
# ---------------------------------------------------------------------------


class _TinyFlowBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(2, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.norm(self.conv(x)))


class _TinyDecoderResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.leaky_relu(self.conv1(x), 0.1))


class _TinyS3GenFlow(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.down_blocks = nn.ModuleList([_TinyFlowBlock(channels), _TinyFlowBlock(channels)])
        self.up_blocks = nn.ModuleList([_TinyFlowBlock(channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.down_blocks:
            x = blk(x)
        for blk in self.up_blocks:
            x = blk(x)
        return x


class _TinyS3GenDecoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList([_TinyDecoderResBlock(channels), _TinyDecoderResBlock(channels)])
        self.out_proj = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.resblocks:
            x = blk(x)
        return self.out_proj(x)


class _TinyS3GenModel(nn.Module):
    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.flow = _TinyS3GenFlow(channels)
        self.decoder = _TinyS3GenDecoder(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.flow(x))


def test_inspect_s3gen_block_sensitivity_and_bit_exact_non_mutation(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = _TinyS3GenModel(channels=8)
    before_checksum = compute_module_checksum(model)

    x_a = torch.randn(1, 8, 24)
    x_b = x_a + 0.5 * torch.randn(1, 8, 24)
    x_c = torch.randn(1, 8, 18)  # variable length pair

    out_dir = tmp_path / "s3gen_probe_out"
    summary = inspect_s3gen(
        model=model,
        contrast_pairs=[
            {"id": "retroflex_vs_alveolar", "a": x_a, "b": x_b},
            {"id": "duration_contrast", "a": x_a, "b": x_c},
        ],
        output_dir=out_dir,
        cache_format="pt",
    )

    after_checksum = compute_module_checksum(model)
    assert before_checksum == after_checksum
    assert summary["bit_exact_verified"] is True
    assert summary["checksum_before"] == before_checksum
    assert summary["checksum_after"] == after_checksum
    assert summary["num_blocks_probed"] >= 5

    block_names = {b["block_name"] for b in summary["blocks"]}
    assert "flow.down_blocks.0" in block_names
    assert "flow.up_blocks.0" in block_names
    assert "decoder.resblocks.0" in block_names
    assert "decoder.resblocks.1" in block_names

    for blk in summary["blocks"]:
        assert blk["activation_l2_norm"] > 0.0
        assert blk["acoustic_variance"] >= 0.0
        assert blk["contrast_l2_divergence"] > 0.0
        assert -1.0001 <= blk["contrast_cosine_similarity"] <= 1.0001

    # Ranking must be descending by contrast_l2_divergence
    divs = [item["contrast_l2_divergence"] for item in summary["top_sensitive_blocks"]]
    assert divs == sorted(divs, reverse=True)

    # All forward hooks must be cleaned up
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0

    assert (out_dir / "s3gen_probe_summary.json").is_file()
    pt_cache = out_dir / "s3gen_probe_cache.pt"
    assert pt_cache.is_file()
    loaded_cache = torch.load(pt_cache, weights_only=True)
    assert len(loaded_cache) > 0


# ---------------------------------------------------------------------------
# 5. Zero-gradient AST audit of WSP control & probe modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "baselines/random_edit_control.py",
        "probes/inspect_t3.py",
        "probes/inspect_s3gen.py",
    ],
)
def test_zero_gradient_modules_contain_no_grad_or_lora_calls(rel_path: str) -> None:
    source = (WORKTREE_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_attrs = {"backward", "requires_grad_", "Adam", "AdamW", "SGD"}
    forbidden_modules = {"peft", "torch.optim", "baselines.lora_ceiling"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Forbidden attr {node.attr} in {rel_path}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_modules, f"Forbidden import {alias.name} in {rel_path}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            for fm in forbidden_modules:
                assert not node.module.startswith(fm), f"Forbidden import from {node.module} in {rel_path}"


def test_probe_checksum_includes_scalar_batch_counter():
    model = nn.BatchNorm1d(4)
    original = compute_module_checksum(model)
    model.num_batches_tracked.add_(1)
    assert original != compute_module_checksum(model)
