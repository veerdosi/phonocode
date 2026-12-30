"""Zero-gradient matched-parameter, matched-L2-norm random Gaussian edit control.

Given PhonoCode edit metadata (e.g., output from ``verify_constraints.py`` with
``layers`` or ``layer_norms`` specifying target layer names, ``changed_params``,
and ``l2_norm``), this module creates a causal control checkpoint strictly under
``torch.no_grad()``:

- Copies immutable monolingual Chatterbox files (``ve.safetensors``,
  ``tokenizer.json``, ``conds.pt``) untouched.
- Applies deterministic Gaussian perturbations to the exact target layer names
  in ``t3_cfg.safetensors`` and/or ``s3gen.safetensors`` matching both exact
  support size ``k = changed_params`` (dense or sparse) and exact per-layer
  L2 norm within tolerance (default ``1e-5``).
- Saves control ``.safetensors`` files and ``control_metadata.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from safetensors.torch import load_file, save_file

IMMUTABLE_FILES: tuple[str, ...] = (
    "ve.safetensors",
    "tokenizer.json",
    "conds.pt",
)
EDITABLE_CHECKPOINT_FILES: tuple[str, ...] = (
    "t3_cfg.safetensors",
    "s3gen.safetensors",
)
FORBIDDEN_OUTPUT_SEGMENTS: tuple[str, ...] = (
    "phonocode_frozen",
    "chatterbox_base",
    "phonocode_heldout",
)
FORBIDDEN_MULTILINGUAL_PREFIXES: tuple[str, ...] = (
    "mtl_",
    "t3_23lang",
    "t3_mtl23ls_",
)


@dataclass(frozen=True)
class LayerEditTarget:
    """Normalized specification for one layer's matched random perturbation."""

    checkpoint_file: Optional[str]
    layer_name: str
    l2_norm: float
    changed_params: Optional[int] = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_paths(base_dir: Path, output_dir: Path) -> None:
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base checkpoint directory does not exist: {base_dir}")

    resolved_base = base_dir.resolve()
    resolved_out = output_dir.resolve()
    if resolved_out == resolved_base:
        raise ValueError(
            f"Refusing to overwrite base checkpoint directory in place: {resolved_out}"
        )

    out_str_lower = str(output_dir).lower()
    resolved_str_lower = str(resolved_out).lower()
    for forbidden in FORBIDDEN_OUTPUT_SEGMENTS:
        if forbidden in out_str_lower or forbidden in resolved_str_lower:
            raise ValueError(
                f"Refusing to write control checkpoint to protected path containing "
                f"'{forbidden}': {output_dir}"
            )


def _check_monolingual_filename(filename: str) -> None:
    lower = Path(filename).name.lower()
    for prefix in FORBIDDEN_MULTILINGUAL_PREFIXES:
        if lower.startswith(prefix):
            raise ValueError(
                f"Multilingual checkpoint file '{filename}' is forbidden by PhonoCode "
                f"monolingual-base policy."
            )
    if lower in IMMUTABLE_FILES:
        raise ValueError(
            f"Refusing to perturb immutable checkpoint file '{filename}'."
        )
    if lower not in EDITABLE_CHECKPOINT_FILES:
        raise ValueError(
            f"Unsupported target checkpoint file '{filename}'. "
            f"Expected one of {EDITABLE_CHECKPOINT_FILES}."
        )


def _split_checkpoint_and_layer(raw_name: str) -> tuple[Optional[str], str]:
    for sep in ("::", ":"):
        if sep in raw_name:
            prefix, rest = raw_name.split(sep, 1)
            prefix_name = Path(prefix).name
            if prefix_name.endswith(".safetensors"):
                return prefix_name, rest
    return None, raw_name


def _extract_changed_params(entry: Mapping[str, Any]) -> Optional[int]:
    for key in ("changed_params", "changed_param_count", "param_count", "k", "nnz"):
        if key in entry and entry[key] is not None:
            return int(entry[key])
    return None


def _extract_l2_norm(entry: Mapping[str, Any]) -> float:
    for key in ("l2_norm", "frobenius_norm", "delta_l2_norm", "norm"):
        if key in entry and entry[key] is not None:
            return float(entry[key])
    raise ValueError(
        f"Layer metadata entry is missing an L2 norm field (expected one of "
        f"'l2_norm', 'frobenius_norm', 'delta_l2_norm', 'norm'): {dict(entry)}"
    )


def parse_edit_metadata(metadata: Mapping[str, Any]) -> list[LayerEditTarget]:
    """Normalize edit metadata from ``verify_constraints.py`` or delta specs.

    Supported shapes:
    - ``{"layer_norms": {"t3_cfg.safetensors": {"layer": {"changed_params": k, "l2_norm": v}}}}``
    - ``{"layer_norms": {"t3_cfg.safetensors::layer": {"changed_params": k, "l2_norm": v}}}``
    - ``{"layer_norms": {"layer": {"file": "t3_cfg.safetensors", "changed_params": k, "l2_norm": v}}}``
    - ``{"layers": [{"file": "...", "name": "...", "changed_params": k, "l2_norm": v}]}``
    - ``{"layers": {...}}`` (same dict formats as ``layer_norms``)
    """
    raw_layers = metadata.get("layers")
    if raw_layers is None:
        raw_layers = metadata.get("layer_norms")
    if raw_layers is None:
        raise ValueError(
            "Edit metadata must contain a 'layers' or 'layer_norms' field."
        )

    targets: list[LayerEditTarget] = []

    if isinstance(raw_layers, list):
        for idx, item in enumerate(raw_layers):
            if not isinstance(item, Mapping):
                raise ValueError(f"Expected mapping at layers[{idx}], got {type(item)}")
            raw_name = item.get("name") or item.get("layer") or item.get("param_name")
            if not raw_name:
                raise ValueError(f"Missing layer name at layers[{idx}]: {dict(item)}")
            parsed_ckpt, layer_name = _split_checkpoint_and_layer(str(raw_name))
            ckpt = (
                item.get("file")
                or item.get("checkpoint")
                or item.get("checkpoint_file")
                or parsed_ckpt
            )
            ckpt_name = Path(str(ckpt)).name if ckpt is not None else None
            if ckpt_name is not None:
                _check_monolingual_filename(ckpt_name)
            targets.append(
                LayerEditTarget(
                    checkpoint_file=ckpt_name,
                    layer_name=layer_name,
                    l2_norm=_extract_l2_norm(item),
                    changed_params=_extract_changed_params(item),
                )
            )
        return targets

    if isinstance(raw_layers, Mapping):
        for top_key, top_val in raw_layers.items():
            if not isinstance(top_val, Mapping):
                raise ValueError(
                    f"Expected mapping for layer metadata key '{top_key}', got {type(top_val)}"
                )
            top_key_name = Path(str(top_key)).name
            # Nested by checkpoint filename: {"t3_cfg.safetensors": {"layer": {...}}}
            if top_key_name.endswith(".safetensors") and not any(
                k in top_val
                for k in ("l2_norm", "frobenius_norm", "delta_l2_norm", "norm")
            ):
                _check_monolingual_filename(top_key_name)
                for layer_key, spec in top_val.items():
                    if not isinstance(spec, Mapping):
                        raise ValueError(
                            f"Expected mapping for '{top_key_name}::{layer_key}', "
                            f"got {type(spec)}"
                        )
                    targets.append(
                        LayerEditTarget(
                            checkpoint_file=top_key_name,
                            layer_name=str(layer_key),
                            l2_norm=_extract_l2_norm(spec),
                            changed_params=_extract_changed_params(spec),
                        )
                    )
            else:
                parsed_ckpt, layer_name = _split_checkpoint_and_layer(str(top_key))
                ckpt = (
                    top_val.get("file")
                    or top_val.get("checkpoint")
                    or top_val.get("checkpoint_file")
                    or parsed_ckpt
                )
                ckpt_name = Path(str(ckpt)).name if ckpt is not None else None
                if ckpt_name is not None:
                    _check_monolingual_filename(ckpt_name)
                targets.append(
                    LayerEditTarget(
                        checkpoint_file=ckpt_name,
                        layer_name=layer_name,
                        l2_norm=_extract_l2_norm(top_val),
                        changed_params=_extract_changed_params(top_val),
                    )
                )
        return targets

    raise ValueError(
        f"Unsupported 'layers'/'layer_norms' type: {type(raw_layers).__name__}"
    )


def _derive_layer_seed(seed: int, checkpoint_file: str, layer_name: str) -> int:
    payload = f"{seed}:{checkpoint_file}:{layer_name}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


@torch.no_grad()
def _perturb_tensor(
    tensor: torch.Tensor,
    target_l2_norm: float,
    target_changed_params: Optional[int],
    layer_seed: int,
    tolerance: float = 1e-5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply a matched-support, matched-L2-norm Gaussian perturbation."""
    if not tensor.is_floating_point():
        raise ValueError(
            f"Cannot apply Gaussian perturbation to non-floating tensor of dtype {tensor.dtype}"
        )

    numel = tensor.numel()
    k = numel if target_changed_params is None else int(target_changed_params)
    if k < 0 or k > numel:
        raise ValueError(
            f"Invalid changed_params={k} for tensor with numel={numel}"
        )
    if target_l2_norm < 0.0 or not math.isfinite(target_l2_norm):
        raise ValueError(f"Invalid target l2_norm={target_l2_norm}")

    mode = "dense" if k == numel else "sparse"
    if k == 0 or target_l2_norm == 0.0:
        return tensor.clone(), {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": numel,
            "mode": mode,
            "target_changed_params": 0 if target_l2_norm == 0.0 else k,
            "achieved_changed_params": 0,
            "target_l2_norm": float(target_l2_norm),
            "achieved_l2_norm": 0.0,
            "relative_l2_error": 0.0,
        }

    orig_dtype = tensor.dtype
    orig_f64 = tensor.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(layer_seed)

    if k == numel:
        active_idx: Optional[torch.Tensor] = None
        noise = torch.randn(numel, generator=gen, dtype=torch.float64)
    else:
        active_idx = torch.randperm(numel, generator=gen)[:k]
        active_idx, _ = torch.sort(active_idx)
        noise = torch.randn(k, generator=gen, dtype=torch.float64)

    # Guard against exact zero draws on active coordinates.
    zero_mask = noise == 0.0
    if bool(zero_mask.any()):
        noise = noise.clone()
        noise[zero_mask] = 1e-3

    noise_norm = float(torch.linalg.vector_norm(noise).item())
    if noise_norm == 0.0:
        noise = torch.ones_like(noise)
        noise_norm = float(torch.linalg.vector_norm(noise).item())

    scaled = noise * (target_l2_norm / noise_norm)

    updated_f64 = orig_f64.clone()
    if active_idx is None:
        updated_f64.add_(scaled)
    else:
        updated_f64[active_idx] = updated_f64[active_idx] + scaled

    updated_cast = updated_f64.to(orig_dtype)
    actual_delta = updated_cast.to(torch.float64) - orig_f64

    # If low-precision rounding snapped any selected coordinate back to original,
    # nudge only those snapped active coordinates by 1 ULP and rescale others
    # (when k > 1) to preserve both exact support count k and exact L2 norm.
    if active_idx is None:
        active_delta = actual_delta
    else:
        active_delta = actual_delta[active_idx]

    zero_after_cast = active_delta == 0.0
    if bool(zero_after_cast.any()):
        orig_cast = orig_f64.to(orig_dtype)
        signs = torch.where(scaled >= 0.0, 1.0, -1.0)
        if active_idx is None:
            zero_positions = torch.nonzero(zero_after_cast, as_tuple=False).squeeze(-1)
            base_vals = orig_cast[zero_positions]
            dir_targets = torch.where(
                signs[zero_positions] > 0.0,
                torch.full_like(base_vals, float("inf")),
                torch.full_like(base_vals, float("-inf")),
            )
            nudged = torch.nextafter(base_vals, dir_targets)
            updated_cast[zero_positions] = nudged
        else:
            local_zero = torch.nonzero(zero_after_cast, as_tuple=False).squeeze(-1)
            global_zero = active_idx[local_zero]
            base_vals = orig_cast[global_zero]
            dir_targets = torch.where(
                signs[local_zero] > 0.0,
                torch.full_like(base_vals, float("inf")),
                torch.full_like(base_vals, float("-inf")),
            )
            nudged = torch.nextafter(base_vals, dir_targets)
            updated_cast[global_zero] = nudged

            # Rescale the non-nudged active coordinates to preserve target L2 norm
            non_zero_local = torch.nonzero(~zero_after_cast, as_tuple=False).squeeze(-1)
            if non_zero_local.numel() > 0:
                fixed_sq = float(
                    torch.sum(
                        (updated_cast[global_zero].to(torch.float64) - orig_f64[global_zero]) ** 2
                    ).item()
                )
                rem_sq = max(target_l2_norm * target_l2_norm - fixed_sq, 0.0)
                if rem_sq > 0.0:
                    rem_global = active_idx[non_zero_local]
                    rem_vals = scaled[non_zero_local]
                    rem_norm = float(torch.linalg.vector_norm(rem_vals).item())
                    if rem_norm > 0.0:
                        rescaled = rem_vals * (math.sqrt(rem_sq) / rem_norm)
                        updated_cast[rem_global] = (orig_f64[rem_global] + rescaled).to(orig_dtype)

        actual_delta = updated_cast.to(torch.float64) - orig_f64

    achieved_changed = int((actual_delta != 0.0).sum().item())
    achieved_norm = float(torch.linalg.vector_norm(actual_delta).item())
    rel_err = (
        abs(achieved_norm - target_l2_norm) / max(target_l2_norm, 1e-12)
        if target_l2_norm > 0.0
        else abs(achieved_norm)
    )

    if achieved_changed != k:
        raise RuntimeError(
            f"Achieved changed_params={achieved_changed} does not match target k={k} "
            f"(dtype={orig_dtype}, target_l2_norm={target_l2_norm})."
        )
    if rel_err > tolerance and abs(achieved_norm - target_l2_norm) > tolerance:
        raise RuntimeError(
            f"Achieved L2 norm {achieved_norm:.8g} deviates from target {target_l2_norm:.8g} "
            f"(rel_err={rel_err:.3e} > tol={tolerance:.3e}, dtype={orig_dtype})."
        )

    result_tensor = updated_cast.reshape(tensor.shape).contiguous()
    stats = {
        "shape": list(tensor.shape),
        "dtype": str(orig_dtype),
        "numel": numel,
        "mode": mode,
        "target_changed_params": k,
        "achieved_changed_params": achieved_changed,
        "target_l2_norm": float(target_l2_norm),
        "achieved_l2_norm": achieved_norm,
        "relative_l2_error": rel_err,
    }
    return result_tensor, stats


@torch.no_grad()
def generate_random_edit_control(
    edit_metadata: Mapping[str, Any] | str | Path,
    base_dir: str | Path,
    output_dir: str | Path,
    seed: int = 1337,
    tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Generate a matched-parameter, matched-L2-norm random Gaussian control checkpoint.

    Args:
        edit_metadata: Path to edit metadata JSON or already-loaded mapping.
        base_dir: Directory containing frozen monolingual Chatterbox checkpoint files.
        output_dir: Destination directory for the control checkpoint and metadata.
        seed: Deterministic RNG seed.
        tolerance: Maximum allowed relative/absolute L2 norm error per layer.

    Returns:
        Dictionary saved to ``<output_dir>/control_metadata.json``.
    """
    base_path = Path(base_dir)
    out_path = Path(output_dir)
    _validate_paths(base_path, out_path)

    metadata_source: Optional[str] = None
    if isinstance(edit_metadata, (str, Path)):
        metadata_path = Path(edit_metadata)
        metadata_source = str(metadata_path)
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata_dict = json.load(handle)
    else:
        metadata_dict = dict(edit_metadata)

    targets = parse_edit_metadata(metadata_dict)
    if not targets:
        raise ValueError("Edit metadata specifies zero target layers.")

    # Load available editable checkpoints from base_dir
    loaded_checkpoints: dict[str, dict[str, torch.Tensor]] = {}
    for ckpt_file in EDITABLE_CHECKPOINT_FILES:
        ckpt_path = base_path / ckpt_file
        if ckpt_path.is_file():
            loaded_checkpoints[ckpt_file] = load_file(str(ckpt_path), device="cpu")

    if not loaded_checkpoints:
        raise FileNotFoundError(
            f"None of the editable checkpoints {EDITABLE_CHECKPOINT_FILES} were found "
            f"in {base_path}"
        )

    # Resolve target checkpoint file for every target layer and detect duplicates
    resolved_targets: list[LayerEditTarget] = []
    seen_keys: set[tuple[str, str]] = set()
    for target in targets:
        ckpt_file = target.checkpoint_file
        if ckpt_file is None:
            matches = [
                fname
                for fname, state in loaded_checkpoints.items()
                if target.layer_name in state
            ]
            if len(matches) == 0:
                raise KeyError(
                    f"Target layer '{target.layer_name}' not found in any loaded "
                    f"checkpoint under {base_path}: {sorted(loaded_checkpoints.keys())}"
                )
            if len(matches) > 1:
                raise ValueError(
                    f"Target layer '{target.layer_name}' is ambiguous across checkpoints "
                    f"{matches}; qualify it with '<checkpoint>::<layer_name>'."
                )
            ckpt_file = matches[0]
        else:
            if ckpt_file not in loaded_checkpoints:
                raise FileNotFoundError(
                    f"Target checkpoint '{ckpt_file}' not found in {base_path}"
                )
            if target.layer_name not in loaded_checkpoints[ckpt_file]:
                raise KeyError(
                    f"Target layer '{target.layer_name}' not found in {ckpt_file}"
                )

        pair = (ckpt_file, target.layer_name)
        if pair in seen_keys:
            raise ValueError(f"Duplicate layer specification in edit metadata: {pair}")
        seen_keys.add(pair)
        resolved_targets.append(
            LayerEditTarget(
                checkpoint_file=ckpt_file,
                layer_name=target.layer_name,
                l2_norm=target.l2_norm,
                changed_params=target.changed_params,
            )
        )

    out_path.mkdir(parents=True, exist_ok=True)

    # Copy immutable files untouched
    immutable_record: dict[str, dict[str, Any]] = {}
    for imm_file in IMMUTABLE_FILES:
        src_file = base_path / imm_file
        if src_file.is_file():
            dst_file = out_path / imm_file
            shutil.copy2(src_file, dst_file)
            immutable_record[imm_file] = {
                "copied": True,
                "sha256": _sha256_file(dst_file),
            }

    # Apply matched perturbations per target layer
    edited_files: set[str] = set()
    layer_reports: dict[str, dict[str, Any]] = {}
    total_target_params = 0
    total_achieved_params = 0
    total_target_sq_norm = 0.0
    total_achieved_sq_norm = 0.0
    max_rel_err = 0.0

    for target in resolved_targets:
        assert target.checkpoint_file is not None
        ckpt_file = target.checkpoint_file
        layer_name = target.layer_name
        edited_files.add(ckpt_file)

        orig_tensor = loaded_checkpoints[ckpt_file][layer_name]
        layer_seed = _derive_layer_seed(seed, ckpt_file, layer_name)
        perturbed, stats = _perturb_tensor(
            tensor=orig_tensor,
            target_l2_norm=target.l2_norm,
            target_changed_params=target.changed_params,
            layer_seed=layer_seed,
            tolerance=tolerance,
        )
        loaded_checkpoints[ckpt_file][layer_name] = perturbed

        layer_reports.setdefault(ckpt_file, {})[layer_name] = stats
        total_target_params += stats["target_changed_params"]
        total_achieved_params += stats["achieved_changed_params"]
        total_target_sq_norm += stats["target_l2_norm"] ** 2
        total_achieved_sq_norm += stats["achieved_l2_norm"] ** 2
        max_rel_err = max(max_rel_err, stats["relative_l2_error"])

    # Save edited checkpoints and copy unmodified editable checkpoints untouched
    checkpoint_record: dict[str, dict[str, Any]] = {}
    for ckpt_file in EDITABLE_CHECKPOINT_FILES:
        src_file = base_path / ckpt_file
        if not src_file.is_file():
            continue
        dst_file = out_path / ckpt_file
        if ckpt_file in edited_files:
            save_file(loaded_checkpoints[ckpt_file], str(dst_file))
            checkpoint_record[ckpt_file] = {
                "perturbed": True,
                "sha256": _sha256_file(dst_file),
            }
        else:
            shutil.copy2(src_file, dst_file)
            checkpoint_record[ckpt_file] = {
                "perturbed": False,
                "sha256": _sha256_file(dst_file),
            }

    control_metadata: dict[str, Any] = {
        "control_type": "matched_random_gaussian",
        "zero_gradient": True,
        "seed": int(seed),
        "tolerance": float(tolerance),
        "base_dir": str(base_path),
        "output_dir": str(out_path),
        "metadata_source": metadata_source,
        "immutable_files": immutable_record,
        "checkpoints": checkpoint_record,
        "layers": layer_reports,
        "summary": {
            "num_target_layers": len(resolved_targets),
            "total_target_changed_params": total_target_params,
            "total_achieved_changed_params": total_achieved_params,
            "total_target_l2_norm": math.sqrt(total_target_sq_norm),
            "total_achieved_l2_norm": math.sqrt(total_achieved_sq_norm),
            "max_relative_l2_error": max_rel_err,
        },
    }

    meta_out = out_path / "control_metadata.json"
    with meta_out.open("w", encoding="utf-8") as handle:
        json.dump(control_metadata, handle, indent=2, sort_keys=True)

    return control_metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a zero-gradient matched-parameter, matched-L2-norm random "
            "Gaussian control checkpoint from PhonoCode edit metadata."
        )
    )
    parser.add_argument(
        "--metadata",
        required=True,
        help="Path to edit metadata JSON (e.g., verify_constraints.py output).",
    )
    parser.add_argument(
        "--base-dir",
        required=True,
        help="Directory containing frozen monolingual Chatterbox base files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for control checkpoint and control_metadata.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Deterministic random seed (default: 1337).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Max allowed relative/absolute L2 norm error per layer (default: 1e-5).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = generate_random_edit_control(
        edit_metadata=args.metadata,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        tolerance=args.tolerance,
    )
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
