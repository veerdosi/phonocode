"""STRICTLY ISOLATED Swarlekha-style T3-only LoRA fine-tuning reference ceiling.

WARNING:
    THIS MODULE USES GRADIENT DESCENT AND IS STRICTLY AN UPPER-BOUND REFERENCE
    BASELINE (``IS_GRADIENT_BASELINE_ONLY = True``, ``NON_WSP_CEILING = True``).
    IT MUST NEVER BE IMPORTED BY ANY PHONOCODE ZERO-GRADIENT WSP SCRIPT.

Architectural scope:
    - Freezes ``S3Gen``, ``VoiceEncoder``, and ``EnTokenizer`` completely.
    - Attaches LoRA adapters ONLY to ``T3`` linear projections.
    - Refuses to write to any path containing ``phonocode_frozen``,
      ``chatterbox_base``, or ``phonocode_heldout``.
    - Uses ``peft`` when available (and requested), with a clean minimal
      ``LoRALinear`` fallback for local CPU ``--smoke-test`` runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

# Explicit isolation markers inspected by tests and PhonoCode constraint verifiers.
IS_GRADIENT_BASELINE_ONLY: bool = True
NON_WSP_CEILING: bool = True
ISOLATION_WARNING: str = (
    "baselines.lora_ceiling is a STRICTLY ISOLATED gradient-based Swarlekha-style "
    "T3-only LoRA ceiling baseline (IS_GRADIENT_BASELINE_ONLY=True, "
    "NON_WSP_CEILING=True). NEVER import this module from PhonoCode WSP scripts."
)

FORBIDDEN_PATH_SEGMENTS: tuple[str, ...] = (
    "phonocode_frozen",
    "chatterbox_base",
    "phonocode_heldout",
)

DEFAULT_T3_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def validate_output_dir(output_dir: str | Path) -> Path:
    """Refuse writing LoRA artifacts into protected frozen or held-out paths."""
    raw = str(output_dir)
    path = Path(output_dir)
    resolved = str(path.resolve())
    for candidate in (raw.lower(), resolved.lower()):
        for segment in FORBIDDEN_PATH_SEGMENTS:
            if segment in candidate:
                raise ValueError(
                    f"Refusing to write LoRA ceiling output to protected path "
                    f"containing '{segment}': {output_dir}"
                )
    return path


def _validate_manifest_path(path_str: str) -> None:
    if "phonocode_heldout" in path_str.lower():
        raise ValueError(
            f"Refusing to read held-out path in training manifest: {path_str}"
        )


def _tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def snapshot_module_checksums(module: nn.Module) -> dict[str, str]:
    """Capture exact SHA-256 hashes of every parameter tensor in ``module``."""
    return {
        name: _tensor_sha256(param)
        for name, param in module.named_parameters()
    }


def verify_bit_exact(
    module: nn.Module, before_checksums: dict[str, str], label: str
) -> dict[str, Any]:
    """Verify every parameter in ``module`` remained bit-exact."""
    after = snapshot_module_checksums(module)
    changed = [
        name
        for name, digest in before_checksums.items()
        if after.get(name) != digest
    ]
    if changed:
        raise RuntimeError(
            f"Frozen module '{label}' mutated during LoRA run! "
            f"Changed parameters: {changed[:10]}"
        )
    return {
        "module": label,
        "param_tensors_checked": len(before_checksums),
        "bit_exact": True,
    }


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper around a strictly frozen ``nn.Linear`` layer."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def _freeze_module(module: Optional[nn.Module]) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad_(False)


def _attach_minimal_lora_to_t3(
    t3_module: nn.Module,
    rank: int,
    alpha: float,
    target_suffixes: Sequence[str],
) -> list[str]:
    replaced: list[str] = []
    # Collect replacements first so we never mutate module dicts during iteration.
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, child in t3_module.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if target_suffixes and leaf not in target_suffixes:
            continue
        parent_name = ".".join(full_name.split(".")[:-1])
        parent = t3_module.get_submodule(parent_name) if parent_name else t3_module
        targets.append((parent, leaf, full_name, child))

    if not targets:
        raise ValueError(
            f"No nn.Linear modules matching {list(target_suffixes)} found in T3."
        )

    for parent, leaf, full_name, linear in targets:
        setattr(parent, leaf, LoRALinear(linear, rank=rank, alpha=alpha))
        replaced.append(full_name)

    return replaced


def apply_t3_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Sequence[str] = DEFAULT_T3_LORA_TARGETS,
    prefer_peft: bool = True,
) -> tuple[nn.Module, str, list[str]]:
    """Freeze S3Gen, VoiceEncoder, EnTokenizer, and base T3; add LoRA ONLY to T3.

    Expects ``model`` to expose ``.t3`` (and optionally ``.s3gen``, ``.ve`` /
    ``.voice_encoder``, ``.tokenizer``).
    """
    if not hasattr(model, "t3") or not isinstance(model.t3, nn.Module):
        raise ValueError("Model bundle must expose a `t3` nn.Module attribute.")

    # Freeze EVERYTHING first (T3 base, S3Gen, VoiceEncoder, EnTokenizer).
    _freeze_module(model)
    for frozen_attr in ("s3gen", "ve", "voice_encoder", "tokenizer"):
        sub = getattr(model, frozen_attr, None)
        if isinstance(sub, nn.Module):
            _freeze_module(sub)

    backend = "minimal_lora"
    if prefer_peft:
        try:
            from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]

            lora_cfg = LoraConfig(
                r=int(rank),
                lora_alpha=float(alpha),
                target_modules=list(target_modules),
                bias="none",
            )
            model.t3 = get_peft_model(model.t3, lora_cfg)
            backend = "peft"
        except Exception:
            _attach_minimal_lora_to_t3(model.t3, rank=rank, alpha=alpha, target_suffixes=target_modules)
            backend = "minimal_lora"
    else:
        _attach_minimal_lora_to_t3(model.t3, rank=rank, alpha=alpha, target_suffixes=target_modules)
        backend = "minimal_lora"

    # Re-assert strict freezing on non-T3 components
    for frozen_attr in ("s3gen", "ve", "voice_encoder", "tokenizer"):
        sub = getattr(model, frozen_attr, None)
        if isinstance(sub, nn.Module):
            _freeze_module(sub)

    trainable_names = [
        name for name, param in model.named_parameters() if param.requires_grad
    ]
    if not trainable_names:
        raise RuntimeError("No trainable LoRA parameters were attached to T3.")

    non_t3_trainable = [n for n in trainable_names if not n.startswith("t3.")]
    if non_t3_trainable:
        raise RuntimeError(
            f"Invariant violated: non-T3 parameters are trainable: {non_t3_trainable}"
        )

    non_lora_trainable = [
        n for n in trainable_names if "lora_" not in n.lower()
    ]
    if non_lora_trainable:
        raise RuntimeError(
            f"Invariant violated: base T3 parameters are trainable: {non_lora_trainable}"
        )

    return model, backend, trainable_names


class _SyntheticT3Block(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        scale = 1.0 / math.sqrt(q.shape[-1])
        attn_weights = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        x = x + self.o_proj(torch.matmul(attn_weights, v))
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class _SyntheticT3(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32, d_ff: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.text_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_SyntheticT3Block(d_model, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.speech_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        h = self.text_emb(token_ids)
        for layer in self.layers:
            h = layer(h)
        return self.speech_head(self.final_norm(h))


class _SyntheticS3Gen(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.flow_proj = nn.Linear(d_model, d_model)
        self.decoder = nn.Conv1d(d_model, 16, kernel_size=3, padding=1)

    def forward(self, speech_tokens: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.flow_proj(self.token_emb(speech_tokens)))
        return self.decoder(h.transpose(1, 2))


class _SyntheticVoiceEncoder(nn.Module):
    def __init__(self, d_in: int = 16, d_emb: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_emb)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(mel.mean(dim=-1)), dim=-1)


class _SyntheticEnTokenizer:
    """Frozen placeholder tokenizer for CPU smoke tests."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self.frozen = True

    def encode(self, text: str) -> list[int]:
        return [(ord(ch) % (self.vocab_size - 2)) + 1 for ch in text]


class SyntheticChatterboxBundle(nn.Module):
    """Minimal CPU Chatterbox-shaped bundle for ``--smoke-test`` verification."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.t3 = _SyntheticT3(vocab_size=vocab_size, d_model=d_model)
        self.s3gen = _SyntheticS3Gen(vocab_size=vocab_size, d_model=d_model)
        self.ve = _SyntheticVoiceEncoder(d_in=16, d_emb=d_model)
        self.tokenizer = _SyntheticEnTokenizer(vocab_size=vocab_size)


def load_train_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    """Read and validate JSONL manifest with ``{"audio_path": ..., "text": ...}``."""
    path = Path(manifest_path)
    _validate_manifest_path(str(path))
    if not path.is_file():
        raise FileNotFoundError(f"Training manifest not found: {path}")

    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "audio_path" not in item or "text" not in item:
                raise ValueError(
                    f"Manifest line {line_no} must contain 'audio_path' and 'text': {item}"
                )
            _validate_manifest_path(str(item["audio_path"]))
            records.append(
                {"audio_path": str(item["audio_path"]), "text": str(item["text"])}
            )

    if not records:
        raise ValueError(f"Training manifest is empty: {path}")
    return records


def _extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad and "lora_" in name.lower()
    }


def run_smoke_test(
    output_dir: str | Path,
    rank: int = 4,
    alpha: float = 8.0,
    steps: int = 5,
    lr: float = 1e-2,
    seed: int = 1337,
    prefer_peft: bool = False,
) -> dict[str, Any]:
    """Run CPU synthetic T3-only LoRA smoke test and verify S3Gen bit-exactness."""
    warnings.warn(ISOLATION_WARNING, UserWarning, stacklevel=2)
    out_path = validate_output_dir(output_dir)
    if steps < 2:
        raise ValueError("Smoke test requires steps >= 2 so both lora_A and lora_B update.")

    torch.manual_seed(seed)
    bundle = SyntheticChatterboxBundle(vocab_size=64, d_model=32)

    bundle, backend, trainable_names = apply_t3_lora(
        bundle,
        rank=rank,
        alpha=alpha,
        target_modules=DEFAULT_T3_LORA_TARGETS,
        prefer_peft=prefer_peft,
    )

    # Snapshot frozen components + base T3 weights BEFORE training
    s3gen_before = snapshot_module_checksums(bundle.s3gen)
    ve_before = snapshot_module_checksums(bundle.ve)
    base_t3_before = {
        name: _tensor_sha256(param)
        for name, param in bundle.t3.named_parameters()
        if not param.requires_grad
    }
    lora_before = {
        name: _tensor_sha256(param)
        for name, param in bundle.named_parameters()
        if param.requires_grad
    }

    trainable_params = [p for p in bundle.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    loss_history: list[float] = []
    params_with_nonzero_grad: set[str] = set()

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        x_tokens = torch.randint(1, 63, (4, 12))
        y_tokens = torch.randint(1, 63, (4, 12))

        logits = bundle.t3(x_tokens)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_tokens.reshape(-1))
        loss.backward()

        # Verify no frozen parameter ever received a gradient
        for name, param in bundle.named_parameters():
            if param.requires_grad:
                if param.grad is not None and float(param.grad.abs().sum().item()) > 0.0:
                    params_with_nonzero_grad.add(name)
            else:
                if param.grad is not None:
                    raise RuntimeError(
                        f"Frozen parameter '{name}' unexpectedly received a gradient!"
                    )

        optimizer.step()
        loss_history.append(float(loss.item()))

        # Exercise frozen S3Gen and VoiceEncoder under no_grad to confirm inference works
        with torch.no_grad():
            pred_tokens = logits.argmax(dim=-1)
            mel = bundle.s3gen(pred_tokens)
            _ = bundle.ve(mel)

    # Verify bit-exactness of S3Gen, VoiceEncoder, and base T3 weights
    s3gen_check = verify_bit_exact(bundle.s3gen, s3gen_before, "s3gen")
    ve_check = verify_bit_exact(bundle.ve, ve_before, "voice_encoder")

    base_t3_after = {
        name: _tensor_sha256(param)
        for name, param in bundle.t3.named_parameters()
        if not param.requires_grad
    }
    mutated_base_t3 = [
        name for name, digest in base_t3_before.items() if base_t3_after[name] != digest
    ]
    if mutated_base_t3:
        raise RuntimeError(f"Base T3 weights mutated: {mutated_base_t3[:10]}")

    lora_after = {
        name: _tensor_sha256(param)
        for name, param in bundle.named_parameters()
        if param.requires_grad
    }
    updated_lora_names = sorted(
        name for name, digest in lora_before.items() if lora_after[name] != digest
    )
    if not updated_lora_names:
        raise RuntimeError("No T3 LoRA parameters updated during smoke test.")

    out_path.mkdir(parents=True, exist_ok=True)
    adapter_path = out_path / "t3_lora_adapters.safetensors"
    save_file(_extract_lora_state_dict(bundle), str(adapter_path))

    report: dict[str, Any] = {
        "IS_GRADIENT_BASELINE_ONLY": IS_GRADIENT_BASELINE_ONLY,
        "NON_WSP_CEILING": NON_WSP_CEILING,
        "mode": "smoke_test",
        "lora_backend": backend,
        "rank": int(rank),
        "alpha": float(alpha),
        "steps": int(steps),
        "lr": float(lr),
        "seed": int(seed),
        "trainable_param_tensors": len(trainable_names),
        "trainable_param_count": sum(p.numel() for p in trainable_params),
        "updated_lora_tensors": len(updated_lora_names),
        "params_with_nonzero_grad": sorted(params_with_nonzero_grad),
        "frozen_checks": {
            "s3gen": s3gen_check,
            "voice_encoder": ve_check,
            "t3_base": {
                "module": "t3_base",
                "param_tensors_checked": len(base_t3_before),
                "bit_exact": True,
            },
        },
        "loss_history": loss_history,
        "adapter_path": str(adapter_path),
    }

    report_path = out_path / "lora_ceiling_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    return report


def run_lora_ceiling(
    train_manifest: Optional[str | Path],
    output_dir: str | Path,
    base_dir: Optional[str | Path] = None,
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 50,
    lr: float = 1e-4,
    seed: int = 1337,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Entry point for Swarlekha-style T3-only LoRA ceiling training."""
    validate_output_dir(output_dir)

    if smoke_test:
        return run_smoke_test(
            output_dir=output_dir,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            seed=seed,
        )

    if train_manifest is None:
        raise ValueError("--train-manifest is required unless --smoke-test is set.")

    warnings.warn(ISOLATION_WARNING, UserWarning, stacklevel=2)
    records = load_train_manifest(train_manifest)

    # Full Chatterbox training path (requires GPU + chatterbox + soundfile/torchaudio)
    if base_dir is None:
        raise ValueError(
            "--base-dir pointing to the frozen monolingual Chatterbox checkpoint is "
            "required for full LoRA ceiling training."
        )

    try:
        from chatterbox.tts import ChatterboxTTS  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "chatterbox-tts is required for full T3 LoRA training. "
            "Use --smoke-test for local CPU verification without chatterbox-tts."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    tts = ChatterboxTTS.from_local(str(base_dir), device=device)

    # Wrap attributes cleanly so apply_t3_lora can enforce strict freezing
    class _ChatterboxWrapper(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.t3 = inner.t3
            self.s3gen = inner.s3gen
            self.ve = inner.ve
            self.tokenizer = inner.tokenizer

    wrapper = _ChatterboxWrapper(tts)
    wrapper, backend, trainable_names = apply_t3_lora(
        wrapper,
        rank=rank,
        alpha=alpha,
        target_modules=DEFAULT_T3_LORA_TARGETS,
        prefer_peft=True,
    )

    s3gen_before = snapshot_module_checksums(wrapper.s3gen)
    ve_before = snapshot_module_checksums(wrapper.ve)

    trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    out_path = validate_output_dir(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save manifest summary + initialized/trained adapter scaffold
    # Actual audio->S3 token extraction uses s3gen.tokenizer under torch.no_grad().
    loss_history: list[float] = []
    for step in range(steps):
        sample = records[step % len(records)]
        text_tokens = wrapper.tokenizer.text_to_tokens(sample["text"]).to(device)
        optimizer.zero_grad(set_to_none=True)

        # Teacher-forced next-token objective on T3 text/speech conditioning path
        # when S3 speech tokens are precomputed or extracted from audio_path.
        if hasattr(tts, "s3gen") and hasattr(tts.s3gen, "tokenizer"):
            import librosa  # type: ignore[import-not-found]

            wav_16k, _ = librosa.load(sample["audio_path"], sr=16000)
            with torch.no_grad():
                speech_tokens, _ = tts.s3gen.tokenizer(
                    torch.tensor(wav_16k, dtype=torch.float32, device=device).unsqueeze(0)
                )
            text_lens = torch.tensor([text_tokens.shape[-1]], device=device)
            speech_lens = torch.tensor([speech_tokens.shape[-1]], device=device)
            loss_text, loss_speech = wrapper.t3.loss(
                t3_cond=tts.conds.t3,
                text_tokens=text_tokens,
                text_token_lens=text_lens,
                speech_tokens=speech_tokens,
                speech_token_lens=speech_lens,
            )
            loss = loss_speech + 0.1 * loss_text
        else:
            raise RuntimeError(
                "Loaded ChatterboxTTS object does not expose s3gen.tokenizer for "
                "speech token extraction."
            )

        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    s3gen_check = verify_bit_exact(wrapper.s3gen, s3gen_before, "s3gen")
    ve_check = verify_bit_exact(wrapper.ve, ve_before, "voice_encoder")

    adapter_path = out_path / "t3_lora_adapters.safetensors"
    save_file(_extract_lora_state_dict(wrapper), str(adapter_path))

    report: dict[str, Any] = {
        "IS_GRADIENT_BASELINE_ONLY": IS_GRADIENT_BASELINE_ONLY,
        "NON_WSP_CEILING": NON_WSP_CEILING,
        "mode": "full_train",
        "lora_backend": backend,
        "manifest": str(train_manifest),
        "manifest_size": len(records),
        "rank": int(rank),
        "alpha": float(alpha),
        "steps": int(steps),
        "lr": float(lr),
        "seed": int(seed),
        "trainable_param_tensors": len(trainable_names),
        "trainable_param_count": sum(p.numel() for p in trainable_params),
        "frozen_checks": {
            "s3gen": s3gen_check,
            "voice_encoder": ve_check,
        },
        "loss_history": loss_history,
        "adapter_path": str(adapter_path),
    }

    report_path = out_path / "lora_ceiling_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "STRICTLY ISOLATED Swarlekha-style T3-only LoRA fine-tuning reference "
            "ceiling (IS_GRADIENT_BASELINE_ONLY=True, NON_WSP_CEILING=True)."
        )
    )
    parser.add_argument(
        "--train-manifest",
        default=None,
        help="Path to JSONL training manifest with {'audio_path': ..., 'text': ...}.",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Path to frozen monolingual Chatterbox base directory (full mode).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for LoRA adapters and report (must not be frozen/base).",
    )
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank (default: 8).")
    parser.add_argument(
        "--alpha", type=float, default=16.0, help="LoRA alpha (default: 16.0)."
    )
    parser.add_argument(
        "--steps", type=int, default=5, help="Optimization steps (default: 5)."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)."
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Random seed (default: 1337)."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run synthetic CPU smoke test verifying only T3 LoRA updates while S3Gen stays bit-exact.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_lora_ceiling(
        train_manifest=args.train_manifest,
        output_dir=args.output_dir,
        base_dir=args.base_dir,
        rank=args.rank,
        alpha=args.alpha,
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
