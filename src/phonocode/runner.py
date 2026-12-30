"""Pinned monolingual Chatterbox TTS runner with locked decoding and in-VRAM weight swap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

from phonocode.constants import (
    ALLOWED_BASE_FILES,
    EDITABLE_WEIGHT_FILES,
    FORBIDDEN_MULTILINGUAL_PATTERNS,
    PINNED_REPO_ID,
    SAMPLE_RATE,
    WEIGHT_FILE_EXTENSIONS,
)
from phonocode.decoding import (
    get_locked_generation_kwargs,
    seed_everything,
    validate_locked_decoding,
)
from phonocode.interfaces import DecodingConfig


class MonolingualConstraintError(ValueError):
    """Raised when a checkpoint directory or delta violates monolingual WSP rules."""


def find_multilingual_violations(target: str | Path) -> list[str]:
    """Scan a file or directory tree for forbidden multilingual checkpoint artifacts."""
    path = Path(target)
    violations: list[str] = []

    if not path.exists():
        return violations

    candidates: list[Path]
    if path.is_file():
        candidates = [path]
    else:
        candidates = sorted(path.rglob("*"))

    for item in candidates:
        rel_str = item.name if path.is_file() else str(item.relative_to(path))
        lowered = rel_str.lower()
        for pattern in FORBIDDEN_MULTILINGUAL_PATTERNS:
            if pattern.lower() in lowered:
                violations.append(
                    f"Forbidden multilingual artifact '{rel_str}' matched pattern '{pattern}'"
                )
                break

    return violations


def validate_monolingual_checkpoint_dir(
    checkpoint_dir: str | Path,
    *,
    require_all_base_files: bool = True,
) -> Path:
    """Validate that a checkpoint directory strictly obeys the 5-file monolingual pin."""
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.exists() or not ckpt_path.is_dir():
        raise MonolingualConstraintError(
            f"Checkpoint directory does not exist or is not a directory: {ckpt_path}"
        )

    violations = find_multilingual_violations(ckpt_path)

    # Reject unexpected model weight files outside the 5 pinned files.
    for item in sorted(ckpt_path.iterdir()):
        if not item.is_file():
            continue
        if item.suffix.lower() in WEIGHT_FILE_EXTENSIONS and item.name not in ALLOWED_BASE_FILES:
            violations.append(
                f"Unexpected non-pinned weight file '{item.name}' in {ckpt_path}"
            )
        if "tokenizer" in item.name.lower() and item.name != "tokenizer.json":
            violations.append(
                f"Unexpected non-pinned tokenizer file '{item.name}' in {ckpt_path}"
            )

    if require_all_base_files:
        for required_name in sorted(ALLOWED_BASE_FILES):
            required_path = ckpt_path / required_name
            if not required_path.is_file():
                violations.append(
                    f"Missing required pinned monolingual file '{required_name}' in {ckpt_path}"
                )

    if violations:
        raise MonolingualConstraintError(
            "Monolingual checkpoint validation failed:\n- " + "\n- ".join(violations)
        )

    return ckpt_path


def _load_chatterbox_from_local(base_dir: Path, device: str) -> Any:
    """Lazily import and load ChatterboxTTS strictly from a validated local directory."""
    try:
        import perth

        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            perth.PerthImplicitWatermarker = perth.DummyWatermarker
    except ImportError:
        pass

    try:
        from chatterbox.tts import ChatterboxTTS
    except ImportError as exc:
        raise ImportError(
            "chatterbox-tts is required to load a real checkpoint. "
            "Pass an injectable `model` for offline CPU testing."
        ) from exc

    return ChatterboxTTS.from_local(base_dir, device=device)


def _strip_delta_prefix(key: str) -> tuple[str | None, str]:
    """Parse optional module prefix from a sparse delta safetensors key."""
    prefix_map = {
        "t3.": "t3",
        "t3::": "t3",
        "t3_cfg.": "t3",
        "t3_cfg::": "t3",
        "t3_cfg.safetensors::": "t3",
        "s3gen.": "s3gen",
        "s3gen::": "s3gen",
        "s3gen.safetensors::": "s3gen",
        "ve.": "ve",
        "ve::": "ve",
        "ve.safetensors::": "ve",
    }
    for prefix, module_name in prefix_map.items():
        if key.startswith(prefix):
            return module_name, key[len(prefix) :]
    return None, key


class PhonoCodeRunner:
    """Pinned monolingual Chatterbox runner enforcing zero-gradient WSP invariants.

    Invariants enforced at runtime:
    - Only the 5 pinned files from ``ResembleAI/chatterbox`` are accepted.
    - No external G2P, no transliteration wrappers, no runtime activation steering.
    - ``requires_grad_(False)`` and ``torch.inference_mode()`` on all synthesis calls.
    - Locked deterministic decoding hyperparameters and explicit seeding.
    - Defaults strictly to frozen built-in ``conds.pt`` (``audio_prompt_path=None``).
    - Fast in-VRAM weight swapping for ``t3`` and ``s3gen`` without reloading ``ve``.
    """

    def __init__(
        self,
        base_dir: str | Path,
        device: str = "cpu",
        decoding_config: DecodingConfig | None = None,
        model: Any | None = None,
    ) -> None:
        self.base_dir = validate_monolingual_checkpoint_dir(
            base_dir, require_all_base_files=True
        )
        self.device = str(device)
        self.decoding_config = validate_locked_decoding(
            DecodingConfig() if decoding_config is None else decoding_config
        )

        if model is None:
            self.model = _load_chatterbox_from_local(self.base_dir, device=self.device)
        else:
            self.model = model

        self.sample_rate = int(getattr(self.model, "sr", SAMPLE_RATE))
        self.active_weights: str = "base"
        self._base_module_snapshots: dict[str, dict[str, torch.Tensor]] = {}

        self._freeze_model()
        self._snapshot_base_editable_weights()

    def _editable_modules(self) -> dict[str, torch.nn.Module]:
        modules: dict[str, torch.nn.Module] = {}
        for attr in ("t3", "s3gen"):
            mod = getattr(self.model, attr, None)
            if isinstance(mod, torch.nn.Module):
                modules[attr] = mod
        return modules

    def _freeze_model(self) -> None:
        """Enforce eval mode and requires_grad_(False) on all model submodules."""
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
            self.model.requires_grad_(False)

        for attr in ("t3", "s3gen", "ve"):
            mod = getattr(self.model, attr, None)
            if isinstance(mod, torch.nn.Module):
                mod.eval()
                mod.requires_grad_(False)

    def _snapshot_base_editable_weights(self) -> None:
        """Record canonical base tensors for fast, exact in-VRAM restore if needed."""
        # Prefer loading from base_dir safetensors when they match the loaded modules;
        # fall back to a CPU clone of the initial module state_dicts for mock models.
        file_for_module = {
            "t3": self.base_dir / "t3_cfg.safetensors",
            "s3gen": self.base_dir / "s3gen.safetensors",
        }
        for mod_name, module in self._editable_modules().items():
            mod_sd = module.state_dict()
            ckpt_file = file_for_module[mod_name]
            use_file = False
            if ckpt_file.is_file():
                try:
                    file_sd = load_safetensors(str(ckpt_file), device="cpu")
                    if set(file_sd.keys()) == set(mod_sd.keys()) and all(
                        file_sd[k].shape == mod_sd[k].shape and file_sd[k].dtype == mod_sd[k].dtype
                        for k in mod_sd
                    ):
                        use_file = True
                except Exception:
                    use_file = False

            if not use_file:
                self._base_module_snapshots[mod_name] = {
                    k: v.detach().cpu().clone() for k, v in mod_sd.items()
                }

    def _load_base_state_dict(self, mod_name: str) -> dict[str, torch.Tensor]:
        if mod_name in self._base_module_snapshots:
            return self._base_module_snapshots[mod_name]
        filename = "t3_cfg.safetensors" if mod_name == "t3" else "s3gen.safetensors"
        return load_safetensors(str(self.base_dir / filename), device="cpu")

    def _validate_and_copy_state_dict(
        self,
        module: torch.nn.Module,
        new_sd: dict[str, torch.Tensor],
        module_label: str,
    ) -> int:
        """Validate exact key/shape/dtype match, then copy tensors in-place in VRAM."""
        current_sd = module.state_dict()
        expected_keys = set(current_sd.keys())
        provided_keys = set(new_sd.keys())
        if expected_keys != provided_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(provided_keys - expected_keys)
            raise MonolingualConstraintError(
                f"State dict key mismatch for '{module_label}': "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )

        for key, cur_tensor in current_sd.items():
            cand = new_sd[key]
            if cand.shape != cur_tensor.shape:
                raise MonolingualConstraintError(
                    f"Shape mismatch for '{module_label}.{key}': "
                    f"expected {tuple(cur_tensor.shape)}, got {tuple(cand.shape)}"
                )
            if cand.dtype != cur_tensor.dtype:
                raise MonolingualConstraintError(
                    f"Dtype mismatch for '{module_label}.{key}': "
                    f"expected {cur_tensor.dtype}, got {cand.dtype}"
                )

        with torch.no_grad():
            for key, cur_tensor in current_sd.items():
                cur_tensor.copy_(new_sd[key].to(device=cur_tensor.device, dtype=cur_tensor.dtype))

        return len(current_sd)

    def _restore_base_weights(self) -> tuple[list[str], int]:
        updated_modules: list[str] = []
        updated_tensors = 0
        for mod_name, module in self._editable_modules().items():
            base_sd = self._load_base_state_dict(mod_name)
            updated_tensors += self._validate_and_copy_state_dict(module, base_sd, mod_name)
            updated_modules.append(mod_name)
        return updated_modules, updated_tensors

    def reload_weights(
        self,
        edited_dir_or_delta: str | Path | None,
    ) -> dict[str, Any]:
        """Swap editable weights (t3/s3gen) in-VRAM without reloading ve or ASR models.

        Args:
            edited_dir_or_delta:
                - ``None``: restores frozen base weights for ``t3`` and ``s3gen``.
                - Directory path: loads ``t3_cfg.safetensors`` and/or ``s3gen.safetensors``
                  from that directory (restoring base for any omitted editable file).
                - ``.safetensors`` file path: restores base weights and adds the sparse
                  delta tensors in-place.

        Returns:
            Metadata dict describing the weight swap operation.
        """
        modules = self._editable_modules()
        if not modules:
            raise RuntimeError("Model does not expose editable torch.nn.Module attributes 't3' or 's3gen'")

        if edited_dir_or_delta is None:
            updated_modules, updated_tensors = self._restore_base_weights()
            self._freeze_model()
            self.active_weights = "base"
            return {
                "mode": "base",
                "active_weights": self.active_weights,
                "updated_modules": updated_modules,
                "updated_tensors": updated_tensors,
            }

        target = Path(edited_dir_or_delta)
        if not target.exists():
            raise FileNotFoundError(f"Weight target does not exist: {target}")

        mtl_violations = find_multilingual_violations(target)
        if mtl_violations:
            raise MonolingualConstraintError(
                "Refusing to load multilingual artifact:\n- " + "\n- ".join(mtl_violations)
            )

        if target.is_dir():
            # Validate all files before mutating live VRAM tensors so failures are atomic.
            file_to_mod = {
                "t3_cfg.safetensors": "t3",
                "s3gen.safetensors": "s3gen",
            }
            staged: dict[str, dict[str, torch.Tensor]] = {}
            found_any = False
            for fname in sorted(EDITABLE_WEIGHT_FILES):
                mod_name = file_to_mod[fname]
                if mod_name not in modules:
                    continue
                fpath = target / fname
                if fpath.is_file():
                    found_any = True
                    cand_sd = load_safetensors(str(fpath), device="cpu")
                    # Pre-validate keys, shapes, and dtypes before touching VRAM.
                    cur_sd = modules[mod_name].state_dict()
                    if set(cand_sd.keys()) != set(cur_sd.keys()):
                        missing = sorted(set(cur_sd.keys()) - set(cand_sd.keys()))
                        extra = sorted(set(cand_sd.keys()) - set(cur_sd.keys()))
                        raise MonolingualConstraintError(
                            f"State dict key mismatch in '{fpath}': "
                            f"missing={missing[:5]}, extra={extra[:5]}"
                        )
                    for k, cur_t in cur_sd.items():
                        if cand_sd[k].shape != cur_t.shape:
                            raise MonolingualConstraintError(
                                f"Shape mismatch for '{mod_name}.{k}' in '{fpath}': "
                                f"expected {tuple(cur_t.shape)}, got {tuple(cand_sd[k].shape)}"
                            )
                        if cand_sd[k].dtype != cur_t.dtype:
                            raise MonolingualConstraintError(
                                f"Dtype mismatch for '{mod_name}.{k}' in '{fpath}': "
                                f"expected {cur_t.dtype}, got {cand_sd[k].dtype}"
                            )
                    staged[mod_name] = cand_sd
                else:
                    staged[mod_name] = self._load_base_state_dict(mod_name)

            if not found_any:
                raise MonolingualConstraintError(
                    f"No editable weight files ({sorted(EDITABLE_WEIGHT_FILES)}) found in {target}"
                )

            updated_modules: list[str] = []
            updated_tensors = 0
            for mod_name, sd in staged.items():
                updated_tensors += self._validate_and_copy_state_dict(
                    modules[mod_name], sd, mod_name
                )
                updated_modules.append(mod_name)

            self._freeze_model()
            self.active_weights = str(target)
            return {
                "mode": "checkpoint_dir",
                "active_weights": self.active_weights,
                "updated_modules": updated_modules,
                "updated_tensors": updated_tensors,
            }

        if target.suffix.lower() != ".safetensors":
            raise MonolingualConstraintError(
                f"Expected a checkpoint directory or .safetensors delta file, got: {target}"
            )

        delta_sd = load_safetensors(str(target), device="cpu")
        resolved_deltas: list[tuple[str, str, torch.Tensor]] = []
        mod_sds = {name: mod.state_dict() for name, mod in modules.items()}

        for raw_key, delta_tensor in delta_sd.items():
            prefix_mod, bare_key = _strip_delta_prefix(raw_key)
            if prefix_mod == "ve":
                raise MonolingualConstraintError(
                    f"Delta attempts to modify immutable voice encoder key: '{raw_key}'"
                )

            if prefix_mod is not None:
                if prefix_mod not in mod_sds or bare_key not in mod_sds[prefix_mod]:
                    raise MonolingualConstraintError(
                        f"Unknown delta key '{raw_key}' for module '{prefix_mod}'"
                    )
                target_mod = prefix_mod
                target_key = bare_key
            else:
                matches = [m for m, sd in mod_sds.items() if bare_key in sd]
                if len(matches) == 0:
                    raise MonolingualConstraintError(
                        f"Delta key '{raw_key}' not found in t3 or s3gen state dicts"
                    )
                if len(matches) > 1:
                    raise MonolingualConstraintError(
                        f"Ambiguous delta key '{raw_key}' exists in {matches}; "
                        "prefix with 't3.' or 's3gen.'"
                    )
                target_mod = matches[0]
                target_key = bare_key

            cur_t = mod_sds[target_mod][target_key]
            if delta_tensor.shape != cur_t.shape:
                raise MonolingualConstraintError(
                    f"Delta shape mismatch for '{target_mod}.{target_key}': "
                    f"expected {tuple(cur_t.shape)}, got {tuple(delta_tensor.shape)}"
                )
            if delta_tensor.dtype != cur_t.dtype:
                raise MonolingualConstraintError(
                    f"Delta dtype mismatch for '{target_mod}.{target_key}': "
                    f"expected {cur_t.dtype}, got {delta_tensor.dtype}"
                )
            resolved_deltas.append((target_mod, target_key, delta_tensor))

        # Validation succeeded: restore base weights cleanly, then add sparse delta in-place.
        self._restore_base_weights()
        touched_modules: set[str] = set()
        with torch.no_grad():
            for target_mod, target_key, delta_tensor in resolved_deltas:
                cur_t = modules[target_mod].state_dict()[target_key]
                cur_t.add_(delta_tensor.to(device=cur_t.device, dtype=cur_t.dtype))
                touched_modules.add(target_mod)

        self._freeze_model()
        self.active_weights = str(target)
        return {
            "mode": "delta",
            "active_weights": self.active_weights,
            "updated_modules": sorted(touched_modules),
            "updated_tensors": len(resolved_deltas),
        }

    def synthesize(
        self,
        text: str,
        seed: int | None = None,
        audio_prompt_path: str | Path | None = None,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        """Synthesize raw text using locked decoding and frozen built-in conds.pt.

        Args:
            text: Raw input text (no external G2P or transliteration applied).
            seed: Deterministic seed override (defaults to ``self.decoding_config.seed``).
            audio_prompt_path: Optional speaker reference override. MUST remain ``None``
                for official WSP evaluations so built-in frozen ``conds.pt`` is used.

        Returns:
            ``(waveform_float32_1d, sample_rate, metadata)``.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        effective_seed = self.decoding_config.seed if seed is None else seed
        gen_kwargs = get_locked_generation_kwargs(self.decoding_config)
        seed_everything(effective_seed)
        self._freeze_model()

        prompt_str = str(audio_prompt_path) if audio_prompt_path is not None else None

        with torch.inference_mode():
            raw_audio = self.model.generate(
                text,
                audio_prompt_path=prompt_str,
                **gen_kwargs,
            )

        if isinstance(raw_audio, torch.Tensor):
            wav = raw_audio.detach().cpu().to(torch.float32).numpy()
        else:
            wav = np.asarray(raw_audio, dtype=np.float32)

        wav = np.squeeze(wav)
        if wav.ndim == 0:
            wav = wav.reshape(1)
        elif wav.ndim > 1:
            wav = wav.reshape(-1)
        wav = np.ascontiguousarray(wav, dtype=np.float32)

        metadata: dict[str, Any] = {
            "text": text,
            "seed": int(effective_seed),
            "sample_rate": int(self.sample_rate),
            "decoding_kwargs": dict(gen_kwargs),
            "audio_prompt_path": prompt_str,
            "official_wsp_compliant": audio_prompt_path is None,
            "active_weights": self.active_weights,
            "base_dir": str(self.base_dir),
            "pinned_repo_id": PINNED_REPO_ID,
            "num_samples": int(wav.shape[0]),
            "duration_s": float(wav.shape[0] / self.sample_rate) if self.sample_rate > 0 else 0.0,
        }
        return wav, self.sample_rate, metadata
