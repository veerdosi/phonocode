"""CPU unit tests for pinned monolingual Chatterbox runner and WSP constraint validator."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_safetensors

from phonocode.constants import (
    ALLOWED_BASE_FILES,
    DEFAULT_SEED,
    EDITABLE_WEIGHT_FILES,
    FORBIDDEN_AST_SYMBOLS,
    FORBIDDEN_MULTILINGUAL_PATTERNS,
    IMMUTABLE_BASE_FILES,
    LOCKED_DECODING_KWARGS,
    PINNED_REPO_ID,
    SAMPLE_RATE,
)
from phonocode.decoding import (
    get_locked_generation_kwargs,
    seed_everything,
    validate_locked_decoding,
)
from phonocode.interfaces import ConstraintReport, DecodingConfig
from phonocode.runner import (
    MonolingualConstraintError,
    PhonoCodeRunner,
    validate_monolingual_checkpoint_dir,
)
from phonocode.verify_constraints import (
    check_edit_script_ast,
    compute_sha256,
    main as verify_cli_main,
    verify_constraints,
    verify_constraints_detailed,
)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


class _MockTinyT3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text_emb = torch.nn.Parameter(torch.zeros((4, 6), dtype=torch.float32))
        self.proj = torch.nn.Parameter(torch.ones((3, 6), dtype=torch.float32))


class _MockTinyS3Gen(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_proj = torch.nn.Parameter(torch.full((2, 4), 2.0, dtype=torch.float32))


class _MockTinyVE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = torch.nn.Parameter(torch.full((2, 2), 0.5, dtype=torch.float32))


class _MockChatterboxTTS:
    """Minimal deterministic mock matching ChatterboxTTS surface API."""

    def __init__(self, t3: _MockTinyT3, s3gen: _MockTinyS3Gen, ve: _MockTinyVE) -> None:
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.sr = SAMPLE_RATE
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        text: str,
        *,
        audio_prompt_path: str | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        top_p: float = 1.0,
        min_p: float = 0.05,
        repetition_penalty: float = 1.2,
    ) -> torch.Tensor:
        assert not torch.is_grad_enabled(), "generate must execute under torch.inference_mode()"
        self.calls.append(
            {
                "text": text,
                "audio_prompt_path": audio_prompt_path,
                "exaggeration": exaggeration,
                "cfg_weight": cfg_weight,
                "temperature": temperature,
                "top_p": top_p,
                "min_p": min_p,
                "repetition_penalty": repetition_penalty,
                "grad_enabled": torch.is_grad_enabled(),
            }
        )
        # Produce waveform sensitive to torch RNG, text, t3, and s3gen weights.
        noise = torch.randn(1, 32, dtype=torch.float32)
        bias = (
            self.t3.text_emb.sum()
            + self.t3.proj.sum()
            + self.s3gen.flow_proj.sum()
            + float(len(text))
        )
        return noise + bias * 0.01


def _build_mock_checkpoint_dir(target_dir: Path) -> dict[str, dict[str, torch.Tensor]]:
    """Create all 5 pinned monolingual files using real torch + safetensors."""
    target_dir.mkdir(parents=True, exist_ok=True)

    t3_sd = {
        "text_emb": torch.zeros((4, 6), dtype=torch.float32),
        "proj": torch.ones((3, 6), dtype=torch.float32),
    }
    s3gen_sd = {
        "flow_proj": torch.full((2, 4), 2.0, dtype=torch.float32),
    }
    ve_sd = {
        "enc": torch.full((2, 2), 0.5, dtype=torch.float32),
    }

    save_safetensors(t3_sd, str(target_dir / "t3_cfg.safetensors"))
    save_safetensors(s3gen_sd, str(target_dir / "s3gen.safetensors"))
    save_safetensors(ve_sd, str(target_dir / "ve.safetensors"))
    (target_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"vocab": {"a": 0, "b": 1}}}),
        encoding="utf-8",
    )
    torch.save({"t3": torch.ones(2), "gen": torch.zeros(2)}, target_dir / "conds.pt")

    return {"t3": t3_sd, "s3gen": s3gen_sd, "ve": ve_sd}


def _write_clean_wsp_script(path: Path) -> Path:
    path.write_text(
        '''"""Clean zero-gradient WSP edit script."""
import numpy as np
import torch
from safetensors.torch import load_file, save_file


def apply_spectral_projection_edit(base_path: str, out_path: str) -> None:
    with torch.no_grad():
        sd = load_file(base_path)
        w = sd["text_emb"].clone()
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        color_scale = float(np.mean(s.numpy()))
        sd["text_emb"] = w + 0.0 * color_scale
        save_file(sd, out_path)
''',
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def mock_workspace(tmp_path: Path) -> dict[str, Any]:
    base_dir = tmp_path / "base_ckpt"
    edited_dir = tmp_path / "edited_ckpt"
    state_dicts = _build_mock_checkpoint_dir(base_dir)
    shutil.copytree(base_dir, edited_dir)

    # Apply exact known perturbations:
    # t3.text_emb: 2 elements changed by +3.0 and -4.0 -> L2 = 5.0, Linf = 4.0
    t3_edited = {k: v.clone() for k, v in state_dicts["t3"].items()}
    t3_edited["text_emb"][0, 0] += 3.0
    t3_edited["text_emb"][1, 2] -= 4.0
    save_safetensors(t3_edited, str(edited_dir / "t3_cfg.safetensors"))

    # s3gen.flow_proj: 1 element changed by +12.0 -> L2 = 12.0, Linf = 12.0
    # Combined overall L2 = sqrt(5^2 + 12^2) = 13.0, overall Linf = 12.0
    # Total params = 4*6 + 3*6 + 2*4 = 24 + 18 + 8 = 50; changed = 3; sparsity = 47/50 = 0.94
    s3gen_edited = {k: v.clone() for k, v in state_dicts["s3gen"].items()}
    s3gen_edited["flow_proj"][0, 1] += 12.0
    save_safetensors(s3gen_edited, str(edited_dir / "s3gen.safetensors"))

    edit_script = _write_clean_wsp_script(tmp_path / "clean_edit.py")
    runner_file = tmp_path / "runner.py"
    runner_file.write_text("# frozen runner snapshot\n", encoding="utf-8")
    eval_file = tmp_path / "eval_dev.py"
    eval_file.write_text("# frozen eval snapshot\n", encoding="utf-8")

    expected_hashes = {
        "tokenizer.json": compute_sha256(base_dir / "tokenizer.json"),
        "ve.safetensors": compute_sha256(base_dir / "ve.safetensors"),
        "conds.pt": compute_sha256(base_dir / "conds.pt"),
        str(runner_file): compute_sha256(runner_file),
        str(eval_file): compute_sha256(eval_file),
    }
    expected_hashes_path = tmp_path / "expected_hashes.json"
    expected_hashes_path.write_text(json.dumps(expected_hashes, indent=2), encoding="utf-8")

    return {
        "base_dir": base_dir,
        "edited_dir": edited_dir,
        "edit_script": edit_script,
        "runner_file": runner_file,
        "eval_file": eval_file,
        "expected_hashes": expected_hashes,
        "expected_hashes_path": expected_hashes_path,
        "state_dicts": state_dicts,
    }


# ---------------------------------------------------------------------------
# 1. Constants & Locked Decoding Tests
# ---------------------------------------------------------------------------


def test_constants_pin_values() -> None:
    assert PINNED_REPO_ID == "ResembleAI/chatterbox"
    assert ALLOWED_BASE_FILES == frozenset(
        {"ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"}
    )
    assert EDITABLE_WEIGHT_FILES == frozenset({"t3_cfg.safetensors", "s3gen.safetensors"})
    assert IMMUTABLE_BASE_FILES == frozenset({"tokenizer.json", "ve.safetensors", "conds.pt"})
    assert FORBIDDEN_MULTILINGUAL_PATTERNS == (
        "mtl_",
        "t3_23lang",
        "t3_mtl23ls",
        "grapheme_mtl",
        "multilingual",
    )
    assert FORBIDDEN_AST_SYMBOLS == (
        "torch.autograd",
        "backward",
        "torch.optim",
        "peft",
        "LoRA",
        "espeak",
        "phonemizer",
        "IndicXlit",
    )
    assert LOCKED_DECODING_KWARGS == {
        "exaggeration": 0.5,
        "cfg_weight": 0.5,
        "temperature": 0.8,
        "top_p": 1.0,
        "min_p": 0.05,
        "repetition_penalty": 1.2,
    }
    assert DEFAULT_SEED == 1337
    assert SAMPLE_RATE == 24000


def test_seed_everything_deterministic() -> None:
    seed_everything(1337)
    r1 = random.random()
    n1 = float(np.random.rand())
    t1 = torch.randn(4)

    seed_everything(1337)
    r2 = random.random()
    n2 = float(np.random.rand())
    t2 = torch.randn(4)

    assert r1 == r2
    assert n1 == n2
    assert torch.equal(t1, t2)


@pytest.mark.parametrize(
    "override",
    [
        {"exaggeration": 0.7},
        {"cfg_weight": 0.3},
        {"temperature": 0.9},
        {"top_p": 0.95},
        {"min_p": 0.1},
        {"repetition_penalty": 1.5},
    ],
)
def test_validate_locked_decoding_rejects_overrides(override: dict[str, Any]) -> None:
    bad_cfg = DecodingConfig(**override)
    with pytest.raises(ValueError, match="locked WSP decoding"):
        validate_locked_decoding(bad_cfg)


def test_get_locked_generation_kwargs_returns_fresh_copy() -> None:
    kwargs = get_locked_generation_kwargs()
    assert kwargs == LOCKED_DECODING_KWARGS
    kwargs["exaggeration"] = 999.0
    assert get_locked_generation_kwargs()["exaggeration"] == 0.5


# ---------------------------------------------------------------------------
# 2. Valid Edited Checkpoint (API + CLI)
# ---------------------------------------------------------------------------


def test_valid_edited_checkpoint_api_and_cli(
    mock_workspace: dict[str, Any], tmp_path: Path
) -> None:
    out_json = tmp_path / "report.json"
    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
        expected_hashes=mock_workspace["expected_hashes_path"],
        output_json=out_json,
    )

    assert isinstance(report, ConstraintReport)
    assert report.passed is True
    assert report.violations == ()
    assert report.sha256_verified is True
    assert report.ast_verified is True
    assert report.changed_param_count == 3
    assert math.isclose(report.sparsity_ratio, 47.0 / 50.0, rel_tol=1e-9)
    assert math.isclose(report.layer_norms["text_emb"]["l2_norm"], 5.0, rel_tol=1e-6)
    assert math.isclose(report.layer_norms["text_emb"]["linf_norm"], 4.0, rel_tol=1e-6)
    assert math.isclose(report.layer_norms["flow_proj"]["l2_norm"], 12.0, rel_tol=1e-6)
    assert math.isclose(report.layer_norms["proj"]["l2_norm"], 0.0, abs_tol=1e-9)

    # Verify rich JSON emitted for baselines/random_edit_control.py
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["total_param_count"] == 50
    assert payload["changed_param_count"] == 3
    assert math.isclose(payload["overall_l2_norm"], 13.0, rel_tol=1e-6)
    assert math.isclose(payload["overall_linf_norm"], 12.0, rel_tol=1e-6)
    assert math.isclose(payload["sparsity_ratio"], 0.94, rel_tol=1e-9)
    assert payload["official_wsp_compliant"] is True

    text_emb_layer = payload["layers"]["text_emb"]
    assert text_emb_layer["file"] == "t3_cfg.safetensors"
    assert text_emb_layer["shape"] == [4, 6]
    assert text_emb_layer["dtype"] == "torch.float32"
    assert text_emb_layer["total_params"] == 24
    assert text_emb_layer["changed_params"] == 2
    assert math.isclose(text_emb_layer["l2_norm"], 5.0, rel_tol=1e-6)
    assert math.isclose(text_emb_layer["linf_norm"], 4.0, rel_tol=1e-6)
    assert math.isclose(text_emb_layer["sparsity"], 22.0 / 24.0, rel_tol=1e-9)

    # CLI execution via module entry point
    cli_out_json = tmp_path / "cli_report.json"
    src_dir = Path(__file__).resolve().parents[1] / "src"
    cli_env = dict(os.environ)
    existing_pp = cli_env.get("PYTHONPATH", "")
    cli_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else str(src_dir)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "phonocode.verify_constraints",
            "--base-dir",
            str(mock_workspace["base_dir"]),
            "--edited-dir",
            str(mock_workspace["edited_dir"]),
            "--edit-script",
            str(mock_workspace["edit_script"]),
            "--runner-path",
            str(mock_workspace["runner_file"]),
            "--eval-path",
            str(mock_workspace["eval_file"]),
            "--expected-hashes",
            str(mock_workspace["expected_hashes_path"]),
            "--output-json",
            str(cli_out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=cli_env,
    )
    assert proc.returncode == 0, proc.stderr
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["passed"] is True
    assert cli_payload["changed_param_count"] == 3
    assert json.loads(cli_out_json.read_text(encoding="utf-8")) == cli_payload


# ---------------------------------------------------------------------------
# 3. Multilingual Artifact Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_filename",
    [
        "t3_23lang.safetensors",
        "t3_mtl23ls_v2.safetensors",
        "mtl_tokenizer.json",
        "grapheme_mtl_merged_expanded_v1.json",
        "multilingual_config.json",
    ],
)
@pytest.mark.parametrize("target_key", ["base_dir", "edited_dir"])
def test_rejects_multilingual_files(
    mock_workspace: dict[str, Any], bad_filename: str, target_key: str
) -> None:
    (mock_workspace[target_key] / bad_filename).write_bytes(b"forbidden")

    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
    )
    assert report.passed is False
    assert any("multilingual" in v.lower() for v in report.violations)

    with pytest.raises(MonolingualConstraintError):
        validate_monolingual_checkpoint_dir(mock_workspace[target_key])


# ---------------------------------------------------------------------------
# 4. Key, Shape, and Dtype Mismatches
# ---------------------------------------------------------------------------


def test_rejects_state_dict_key_mismatch(mock_workspace: dict[str, Any]) -> None:
    bad_t3 = {
        "text_emb": torch.zeros((4, 6), dtype=torch.float32),
        # Missing "proj", adding extra "extra_layer"
        "extra_layer": torch.ones((3, 6), dtype=torch.float32),
    }
    save_safetensors(bad_t3, str(mock_workspace["edited_dir"] / "t3_cfg.safetensors"))

    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
    )
    assert report.passed is False
    assert any("key mismatch" in v.lower() for v in report.violations)


def test_rejects_tensor_shape_mismatch(mock_workspace: dict[str, Any]) -> None:
    bad_t3 = {
        "text_emb": torch.zeros((5, 6), dtype=torch.float32),  # wrong shape
        "proj": torch.ones((3, 6), dtype=torch.float32),
    }
    save_safetensors(bad_t3, str(mock_workspace["edited_dir"] / "t3_cfg.safetensors"))

    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
    )
    assert report.passed is False
    assert any("shape mismatch" in v.lower() for v in report.violations)


def test_rejects_tensor_dtype_mismatch(mock_workspace: dict[str, Any]) -> None:
    bad_s3gen = {
        "flow_proj": torch.full((2, 4), 2.0, dtype=torch.float16),  # wrong dtype
    }
    save_safetensors(bad_s3gen, str(mock_workspace["edited_dir"] / "s3gen.safetensors"))

    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
    )
    assert report.passed is False
    assert any("dtype mismatch" in v.lower() for v in report.violations)


# ---------------------------------------------------------------------------
# 5. SHA-256 Tampering Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tamper_target",
    ["tokenizer.json", "ve.safetensors", "conds.pt", "runner.py", "eval_dev.py"],
)
def test_rejects_sha256_tampering(
    mock_workspace: dict[str, Any], tamper_target: str
) -> None:
    if tamper_target in IMMUTABLE_BASE_FILES:
        target_path = mock_workspace["edited_dir"] / tamper_target
        target_path.write_bytes(target_path.read_bytes() + b"TAMPER")
    elif tamper_target == "runner.py":
        mock_workspace["runner_file"].write_text("# tampered runner\n", encoding="utf-8")
    elif tamper_target == "eval_dev.py":
        mock_workspace["eval_file"].write_text("# tampered eval\n", encoding="utf-8")

    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
        expected_hashes=mock_workspace["expected_hashes_path"],
    )
    assert report.passed is False
    assert report.sha256_verified is False
    assert any("sha-256 mismatch" in v.lower() for v in report.violations)


# ---------------------------------------------------------------------------
# 6. Static AST Forbidden Symbol Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        ("torch.autograd import", "import torch.autograd\n"),
        ("torch.autograd from-import", "from torch import autograd\n"),
        ("torch.autograd alias attr", "import torch as t\nx = t.autograd.grad\n"),
        (".backward() call", "def f(loss):\n    loss.backward()\n"),
        ("dynamic getattr backward", "def f(loss):\n    getattr(loss, 'backward')()\n"),
        ("torch.optim import", "import torch.optim\n"),
        ("torch.optim from-import", "from torch.optim import AdamW\n"),
        ("peft import", "import peft\n"),
        ("peft from-import", "from peft import get_peft_model\n"),
        ("LoRA class", "class LoRALinear:\n    pass\n"),
        ("LoRA import", "from adapters import LoraConfig\n"),
        ("espeak import", "import espeak\n"),
        ("espeak subprocess", "import subprocess\nsubprocess.run(['espeak', 'namaste'])\n"),
        ("phonemizer import", "from phonemizer import phonemize\n"),
        ("IndicXlit import", "from IndicXlit import XlitEngine\n"),
        ("IndicXlit ref", "engine = IndicXlit()\n"),
    ],
)
def test_ast_rejects_every_forbidden_symbol(
    mock_workspace: dict[str, Any], tmp_path: Path, label: str, snippet: str
) -> None:
    bad_script = tmp_path / f"bad_{label.replace(' ', '_').replace('.', '_')}.py"
    bad_script.write_text(snippet, encoding="utf-8")

    ast_violations = check_edit_script_ast(bad_script)
    assert len(ast_violations) >= 1, f"Expected violation for {label}"

    report = verify_constraints(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=bad_script,
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
    )
    assert report.passed is False
    assert report.ast_verified is False


def test_ast_passes_clean_wsp_script(mock_workspace: dict[str, Any]) -> None:
    assert check_edit_script_ast(mock_workspace["edit_script"]) == []


# ---------------------------------------------------------------------------
# 7. Official WSP --audio-prompt-path Guard
# ---------------------------------------------------------------------------


def test_rejects_non_none_audio_prompt_in_official_mode(
    mock_workspace: dict[str, Any],
) -> None:
    report, payload = verify_constraints_detailed(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
        audio_prompt_path="speaker_ref.wav",
        allow_prompt_override=False,
    )
    assert report.passed is False
    assert payload["official_wsp_compliant"] is False
    assert any("audio-prompt-path" in v.lower() for v in report.violations)

    # CLI exits non-zero when --audio-prompt-path is supplied without --allow-prompt-override
    exit_code = verify_cli_main(
        [
            "--base-dir",
            str(mock_workspace["base_dir"]),
            "--edited-dir",
            str(mock_workspace["edited_dir"]),
            "--edit-script",
            str(mock_workspace["edit_script"]),
            "--runner-path",
            str(mock_workspace["runner_file"]),
            "--eval-path",
            str(mock_workspace["eval_file"]),
            "--audio-prompt-path",
            "speaker_ref.wav",
        ]
    )
    assert exit_code != 0

    # With explicit --allow-prompt-override, passes while marking official_wsp_compliant=False
    override_report, override_payload = verify_constraints_detailed(
        base_dir=mock_workspace["base_dir"],
        edited_dir=mock_workspace["edited_dir"],
        edit_script=mock_workspace["edit_script"],
        runner_path=mock_workspace["runner_file"],
        eval_path=mock_workspace["eval_file"],
        audio_prompt_path="speaker_ref.wav",
        allow_prompt_override=True,
    )
    assert override_report.passed is True
    assert override_payload["official_wsp_compliant"] is False


# ---------------------------------------------------------------------------
# 8. PhonoCodeRunner: Locked Decoding, Seeding, Inference Mode & In-VRAM Swap
# ---------------------------------------------------------------------------


def test_runner_rejects_invalid_base_dir(tmp_path: Path) -> None:
    empty_dir = tmp_path / "incomplete"
    empty_dir.mkdir()
    mock_model = _MockChatterboxTTS(_MockTinyT3(), _MockTinyS3Gen(), _MockTinyVE())

    with pytest.raises(MonolingualConstraintError, match="Missing required pinned"):
        PhonoCodeRunner(base_dir=empty_dir, model=mock_model)


def test_runner_locked_decoding_seeding_and_prompt_compliance(
    mock_workspace: dict[str, Any],
) -> None:
    t3 = _MockTinyT3()
    s3gen = _MockTinyS3Gen()
    ve = _MockTinyVE()
    # Deliberately enable grads before runner init to prove runner freezes all params.
    t3.requires_grad_(True)
    s3gen.requires_grad_(True)
    ve.requires_grad_(True)

    mock_model = _MockChatterboxTTS(t3, s3gen, ve)
    runner = PhonoCodeRunner(base_dir=mock_workspace["base_dir"], model=mock_model)

    for param in (*t3.parameters(), *s3gen.parameters(), *ve.parameters()):
        assert param.requires_grad is False

    wav1, sr1, meta1 = runner.synthesize("Namaste, meeting start karte hain.")
    wav2, sr2, meta2 = runner.synthesize("Namaste, meeting start karte hain.")

    assert sr1 == SAMPLE_RATE == sr2
    assert wav1.dtype == np.float32
    assert wav1.ndim == 1
    assert np.array_equal(wav1, wav2)
    assert meta1["official_wsp_compliant"] is True
    assert meta1["audio_prompt_path"] is None
    assert meta1["decoding_kwargs"] == LOCKED_DECODING_KWARGS
    assert meta1["seed"] == DEFAULT_SEED

    # Verify exact kwargs passed to ChatterboxTTS.generate
    call0 = mock_model.calls[0]
    assert call0["audio_prompt_path"] is None
    assert call0["grad_enabled"] is False
    for k, expected in LOCKED_DECODING_KWARGS.items():
        assert call0[k] == expected

    # Secondary speaker check override tags official_wsp_compliant=False
    _, _, meta_override = runner.synthesize("Hello", audio_prompt_path="ref.wav")
    assert meta_override["official_wsp_compliant"] is False
    assert meta_override["audio_prompt_path"] == "ref.wav"
    assert mock_model.calls[-1]["audio_prompt_path"] == "ref.wav"


def test_runner_in_vram_reload_weights_swap_delta_and_restore(
    mock_workspace: dict[str, Any], tmp_path: Path
) -> None:
    t3 = _MockTinyT3()
    s3gen = _MockTinyS3Gen()
    ve = _MockTinyVE()
    mock_model = _MockChatterboxTTS(t3, s3gen, ve)
    runner = PhonoCodeRunner(base_dir=mock_workspace["base_dir"], model=mock_model)

    # Track storage pointers to confirm true in-place swap without reallocation or VE reload.
    t3_ptr_before = t3.text_emb.data_ptr()
    s3gen_ptr_before = s3gen.flow_proj.data_ptr()
    ve_before = ve.enc.detach().clone()
    ve_ptr_before = ve.enc.data_ptr()

    wav_base, _, _ = runner.synthesize("Kal office aana hai.", seed=42)

    # 1. Swap to edited checkpoint directory
    swap_info = runner.reload_weights(mock_workspace["edited_dir"])
    assert swap_info["mode"] == "checkpoint_dir"
    assert t3.text_emb.data_ptr() == t3_ptr_before
    assert s3gen.flow_proj.data_ptr() == s3gen_ptr_before
    assert ve.enc.data_ptr() == ve_ptr_before
    assert torch.equal(ve.enc, ve_before)
    assert float(t3.text_emb[0, 0].item()) == pytest.approx(3.0)
    assert float(t3.text_emb[1, 2].item()) == pytest.approx(-4.0)
    assert float(s3gen.flow_proj[0, 1].item()) == pytest.approx(14.0)

    wav_edited, _, meta_edited = runner.synthesize("Kal office aana hai.", seed=42)
    assert not np.array_equal(wav_base, wav_edited)
    assert meta_edited["active_weights"] == str(mock_workspace["edited_dir"])

    # 2. Swap to sparse delta .safetensors (must apply base + delta, NOT edited + delta)
    delta_path = tmp_path / "sparse_delta.safetensors"
    delta_tensor = torch.zeros((4, 6), dtype=torch.float32)
    delta_tensor[0, 0] = 1.5
    save_safetensors({"t3.text_emb": delta_tensor}, str(delta_path))

    delta_info = runner.reload_weights(delta_path)
    assert delta_info["mode"] == "delta"
    assert delta_info["updated_modules"] == ["t3"]
    assert float(t3.text_emb[0, 0].item()) == pytest.approx(1.5)
    assert float(t3.text_emb[1, 2].item()) == pytest.approx(0.0)
    assert float(s3gen.flow_proj[0, 1].item()) == pytest.approx(2.0)  # restored to base
    assert torch.equal(ve.enc, ve_before)

    # 3. Reject invalid/multilingual delta without corrupting live weights
    bad_delta = tmp_path / "t3_23lang_delta.safetensors"
    save_safetensors({"t3.text_emb": delta_tensor}, str(bad_delta))
    with pytest.raises(MonolingualConstraintError):
        runner.reload_weights(bad_delta)
    assert float(t3.text_emb[0, 0].item()) == pytest.approx(1.5)

    # 4. Restore base weights via reload_weights(None)
    restore_info = runner.reload_weights(None)
    assert restore_info["mode"] == "base"
    assert runner.active_weights == "base"
    assert float(t3.text_emb[0, 0].item()) == pytest.approx(0.0)
    assert float(s3gen.flow_proj[0, 1].item()) == pytest.approx(2.0)

    wav_restored, _, _ = runner.synthesize("Kal office aana hai.", seed=42)
    assert np.array_equal(wav_base, wav_restored)
