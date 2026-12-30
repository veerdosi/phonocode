"""Read-only PyTorch forward-hook mechanistic microscope for Chatterbox S3Gen.

Strictly zero-gradient and non-mutating:
- Executes exclusively under ``torch.inference_mode()``.
- Verifies a bit-exact cryptographic SHA-256 checksum over every model
  parameter and buffer BEFORE and AFTER probing.
- Attaches non-mutating forward hooks to ``S3Gen`` acoustic/flow-matching
  blocks and decoder submodules to measure per-block activation norms,
  contrast-pair sensitivity (L2 activation divergence per block), and
  acoustic variance.
- Saves compact ``.npz`` / ``.pt`` activation caches and JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from probes.inspect_t3 import compute_module_checksum

_S3GEN_BLOCK_CONTAINER_KEYWORDS: tuple[str, ...] = (
    "down_blocks",
    "mid_blocks",
    "up_blocks",
    "transformer_blocks",
    "flow_blocks",
    "resblocks",
    "ups",
    "blocks",
    "layers",
)

_S3GEN_SUBMODULE_KEYWORDS: tuple[str, ...] = (
    "flow",
    "estimator",
    "encoder",
    "decoder",
    "mel2wav",
    "hift",
    "vocoder",
)


def _extract_primary_tensor(output: Any) -> Optional[torch.Tensor]:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(output, Mapping):
        for key in ("mel", "wav", "audio", "hidden_states", "out"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    return None


def discover_s3gen_blocks(
    model: nn.Module,
    target_submodules: Optional[Sequence[str]] = None,
) -> list[tuple[str, nn.Module]]:
    """Discover S3Gen flow-matching blocks and acoustic decoder submodules."""
    if target_submodules is not None:
        selected: list[tuple[str, nn.Module]] = []
        for path in target_submodules:
            selected.append((path, model.get_submodule(path)))
        return selected

    discovered: list[tuple[str, nn.Module]] = []
    seen_ids: set[int] = set()

    # 1. Expand known ModuleList block containers (flow-matching / vocoder resblocks)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            leaf = name.split(".")[-1].lower()
            if any(kw in leaf for kw in _S3GEN_BLOCK_CONTAINER_KEYWORDS) or any(
                kw in name.lower() for kw in _S3GEN_SUBMODULE_KEYWORDS
            ):
                for idx, child in enumerate(mod):
                    if id(child) not in seen_ids:
                        seen_ids.add(id(child))
                        full = f"{name}.{idx}" if name else str(idx)
                        discovered.append((full, child))

    # 2. Include top-level / named flow & decoder submodules that aren't pure containers
    for name, mod in model.named_modules():
        if not name or id(mod) in seen_ids or isinstance(mod, nn.ModuleList):
            continue
        leaf = name.split(".")[-1].lower()
        if leaf in _S3GEN_SUBMODULE_KEYWORDS:
            seen_ids.add(id(mod))
            discovered.append((name, mod))

    # 3. Fallback: direct children of the model
    if not discovered:
        for name, child in model.named_children():
            if isinstance(child, nn.ModuleList):
                for idx, item in enumerate(child):
                    discovered.append((f"{name}.{idx}", item))
            else:
                discovered.append((name, child))

    return discovered


def _pool_acoustic(tensor: torch.Tensor) -> torch.Tensor:
    """Pool activation tensor into a fixed-length 1-D float64 vector."""
    t = tensor.detach().to(device="cpu", dtype=torch.float64)
    if t.ndim == 1:
        return t
    if t.ndim == 2:
        return t.mean(dim=0)
    # For (B, C, T) or (B, T, C), mean across batch and last dim if 3D+
    # Keep channel/feature signature consistently across variable durations.
    if t.ndim == 3:
        # Pool over batch (dim=0) and time (dim=-1) -> (dim=1,)
        return t.mean(dim=(0, 2))
    reduce_dims = tuple(range(t.ndim - 1))
    return t.mean(dim=reduce_dims)


def _activation_l2_norm(tensor: torch.Tensor) -> float:
    t = tensor.detach().to(device="cpu", dtype=torch.float64)
    return float(torch.linalg.vector_norm(t).item())


def _acoustic_variance(tensor: torch.Tensor) -> float:
    t = tensor.detach().to(device="cpu", dtype=torch.float64)
    if t.numel() <= 1:
        return 0.0
    return float(torch.var(t, unbiased=False).item())


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f = a.reshape(-1).to(torch.float64)
    b_f = b.reshape(-1).to(torch.float64)
    denom = float(
        torch.linalg.vector_norm(a_f).item() * torch.linalg.vector_norm(b_f).item()
    )
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(a_f, b_f).item() / denom)


def _save_s3gen_cache(
    cache_tensors: dict[str, torch.Tensor],
    output_dir: Path,
    cache_format: str,
) -> Path:
    fmt = cache_format.lower().lstrip(".")
    if fmt == "npz":
        cache_path = output_dir / "s3gen_probe_cache.npz"
        np_dict = {k: v.detach().cpu().numpy() for k, v in cache_tensors.items()}
        np.savez_compressed(cache_path, **np_dict)
        return cache_path
    if fmt == "pt":
        cache_path = output_dir / "s3gen_probe_cache.pt"
        pt_dict = {k: v.detach().cpu() for k, v in cache_tensors.items()}
        torch.save(pt_dict, cache_path)
        return cache_path
    raise ValueError(f"Unsupported cache_format '{cache_format}'; expected 'npz' or 'pt'.")


@torch.inference_mode()
def inspect_s3gen(
    model: nn.Module,
    contrast_pairs: Sequence[Mapping[str, Any]],
    target_submodules: Optional[Sequence[str]] = None,
    output_dir: Optional[str | Path] = None,
    cache_format: str = "npz",
    forward_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
) -> dict[str, Any]:
    """Run read-only forward-hook acoustic microscope on ``S3Gen``.

    Args:
        model: PyTorch ``S3Gen`` module.
        contrast_pairs: Sequence of dicts ``{"id": str, "a": input_a, "b": input_b}``
            (inputs may be tensors or tuples/dicts passed to ``forward_fn``).
        target_submodules: Optional explicit dotted submodule names to hook.
        output_dir: Optional directory to save ``s3gen_probe_summary.json`` and
            ``s3gen_probe_cache.{npz,pt}``.
        cache_format: ``"npz"`` (default) or ``"pt"``.
        forward_fn: Optional custom forward adapter ``(model, sample_input) -> output``.

    Returns:
        Structured summary dictionary with per-block activation norms, contrast-pair
        L2 divergence, acoustic variance, sensitivity ranking, and bit-exact checksum
        verification.
    """
    if not contrast_pairs:
        raise ValueError("contrast_pairs must be a non-empty sequence.")

    was_training = model.training
    model.eval()

    checksum_before = compute_module_checksum(model)

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    blocks = discover_s3gen_blocks(model, target_submodules=target_submodules)
    if not blocks:
        raise ValueError("Could not discover any submodules on the provided S3Gen model.")

    captured: dict[str, torch.Tensor] = {}
    hooks: list[Any] = []

    def _make_hook(block_name: str) -> Callable[[nn.Module, Any, Any], None]:
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            tensor = _extract_primary_tensor(out)
            if tensor is not None:
                captured[block_name] = tensor.detach().cpu().clone()

        return _hook

    def _to_device(inp: Any) -> Any:
        if isinstance(inp, torch.Tensor):
            return inp.to(device)
        if isinstance(inp, tuple):
            return tuple(_to_device(x) for x in inp)
        if isinstance(inp, list):
            return [_to_device(x) for x in inp]
        if isinstance(inp, Mapping):
            return {k: _to_device(v) for k, v in inp.items()}
        return inp

    cache_tensors: dict[str, torch.Tensor] = {}
    block_accum: dict[str, dict[str, list[float]]] = {
        name: {
            "act_l2": [],
            "act_mean_abs": [],
            "acoustic_var": [],
            "contrast_l2": [],
            "contrast_rel_l2": [],
            "contrast_cos": [],
        }
        for name, _ in blocks
    }
    pooled_samples_per_block: dict[str, list[torch.Tensor]] = {
        name: [] for name, _ in blocks
    }
    pair_reports: list[dict[str, Any]] = []

    try:
        for block_name, submod in blocks:
            hooks.append(submod.register_forward_hook(_make_hook(block_name)))

        def _run_one(sample_input: Any) -> dict[str, torch.Tensor]:
            captured.clear()
            inp_dev = _to_device(sample_input)
            if forward_fn is not None:
                _ = forward_fn(model, inp_dev)
            elif isinstance(inp_dev, Mapping):
                _ = model(**inp_dev)
            elif isinstance(inp_dev, tuple):
                _ = model(*inp_dev)
            else:
                _ = model(inp_dev)
            return dict(captured)

        for p_idx, pair in enumerate(contrast_pairs):
            pair_id = str(pair.get("id", f"pair_{p_idx}"))
            acts_a = _run_one(pair["a"])
            acts_b = _run_one(pair["b"])

            per_block_pair: dict[str, dict[str, float]] = {}
            for block_name, _ in blocks:
                ta = acts_a.get(block_name)
                tb = acts_b.get(block_name)
                if ta is None or tb is None:
                    continue

                acc = block_accum[block_name]
                norm_a = _activation_l2_norm(ta)
                norm_b = _activation_l2_norm(tb)
                acc["act_l2"].extend([norm_a, norm_b])
                acc["act_mean_abs"].extend(
                    [
                        float(ta.to(torch.float64).abs().mean().item()),
                        float(tb.to(torch.float64).abs().mean().item()),
                    ]
                )
                acc["acoustic_var"].extend(
                    [_acoustic_variance(ta), _acoustic_variance(tb)]
                )

                pa = _pool_acoustic(ta)
                pb = _pool_acoustic(tb)
                pooled_samples_per_block[block_name].extend([pa, pb])

                if ta.shape == tb.shape:
                    l2_div = float(
                        torch.linalg.vector_norm(
                            ta.to(torch.float64) - tb.to(torch.float64)
                        ).item()
                    )
                    denom = 0.5 * (norm_a + norm_b) + 1e-12
                else:
                    l2_div = float(torch.linalg.vector_norm(pa - pb).item())
                    denom = (
                        0.5
                        * (
                            float(torch.linalg.vector_norm(pa).item())
                            + float(torch.linalg.vector_norm(pb).item())
                        )
                        + 1e-12
                    )

                rel_div = l2_div / denom
                cos_sim = _cosine_sim(pa, pb)
                acc["contrast_l2"].append(l2_div)
                acc["contrast_rel_l2"].append(rel_div)
                acc["contrast_cos"].append(cos_sim)

                per_block_pair[block_name] = {
                    "contrast_l2_divergence": l2_div,
                    "contrast_relative_divergence": rel_div,
                    "contrast_cosine_similarity": cos_sim,
                }

                safe_key = block_name.replace(".", "__")
                cache_tensors[f"pair_{p_idx}__{safe_key}__diff"] = (pa - pb).to(
                    torch.float32
                )

            pair_reports.append({"id": pair_id, "blocks": per_block_pair})
    finally:
        for handle in hooks:
            handle.remove()
        if was_training:
            model.train()

    checksum_after = compute_module_checksum(model)
    if checksum_before != checksum_after:
        raise RuntimeError(
            f"Read-only S3Gen probe detected weight mutation! "
            f"before={checksum_before}, after={checksum_after}"
        )

    def _mean_or_zero(vals: list[float]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    block_summaries: list[dict[str, Any]] = []
    for block_name, submod in blocks:
        acc = block_accum[block_name]
        if not acc["act_l2"]:
            continue
        pooled = pooled_samples_per_block[block_name]
        cross_var = 0.0
        if len(pooled) > 1:
            stacked = torch.stack(pooled, dim=0)
            cross_var = float(torch.var(stacked, dim=0, unbiased=False).mean().item())

        block_summaries.append(
            {
                "block_name": block_name,
                "module_type": type(submod).__name__,
                "activation_l2_norm": _mean_or_zero(acc["act_l2"]),
                "activation_mean_abs": _mean_or_zero(acc["act_mean_abs"]),
                "acoustic_variance": _mean_or_zero(acc["acoustic_var"]),
                "cross_sample_variance": cross_var,
                "contrast_l2_divergence": _mean_or_zero(acc["contrast_l2"]),
                "contrast_relative_divergence": _mean_or_zero(acc["contrast_rel_l2"]),
                "contrast_cosine_similarity": _mean_or_zero(acc["contrast_cos"]),
            }
        )

    ranked = sorted(
        block_summaries,
        key=lambda item: item["contrast_l2_divergence"],
        reverse=True,
    )

    summary: dict[str, Any] = {
        "probe": "s3gen",
        "read_only": True,
        "inference_mode": True,
        "num_blocks_probed": len(block_summaries),
        "checksum_before": checksum_before,
        "checksum_after": checksum_after,
        "bit_exact_verified": True,
        "blocks": block_summaries,
        "top_sensitive_blocks": [
            {
                "block_name": item["block_name"],
                "contrast_l2_divergence": item["contrast_l2_divergence"],
                "contrast_relative_divergence": item["contrast_relative_divergence"],
            }
            for item in ranked
        ],
        "contrast_pairs": pair_reports,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if cache_tensors:
            cache_path = _save_s3gen_cache(cache_tensors, out_path, cache_format)
            summary["cache_path"] = str(cache_path)
        summary_path = out_path / "s3gen_probe_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        summary["summary_path"] = str(summary_path)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only PyTorch forward-hook mechanistic probe for Chatterbox S3Gen."
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Path to frozen monolingual Chatterbox checkpoint directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write s3gen_probe_summary.json and activation cache.",
    )
    parser.add_argument(
        "--cache-format",
        choices=("npz", "pt"),
        default="npz",
        help="Activation cache format (default: npz).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Synthetic speech-token sequence length when running standalone CLI.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Deterministic seed for standalone contrast probe inputs.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        from chatterbox.tts import ChatterboxTTS  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "chatterbox-tts is required to run inspect_s3gen CLI against a checkpoint "
            "directory. Import `inspect_s3gen` directly to probe an in-memory S3Gen module."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = ChatterboxTTS.from_local(str(args.checkpoint_dir), device=device)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    tok_a = torch.randint(0, 4096, (1, args.seq_len), generator=gen)
    tok_b = torch.randint(0, 4096, (1, args.seq_len), generator=gen)

    def _s3gen_forward(s3gen_mod: nn.Module, speech_tokens: torch.Tensor) -> Any:
        return s3gen_mod.inference(
            speech_tokens=speech_tokens,
            ref_dict=tts.conds.gen,
            finalize=True,
        )

    result = inspect_s3gen(
        model=tts.s3gen,
        contrast_pairs=[{"id": "cli_contrast_0", "a": tok_a, "b": tok_b}],
        output_dir=args.output_dir,
        cache_format=args.cache_format,
        forward_fn=_s3gen_forward,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
