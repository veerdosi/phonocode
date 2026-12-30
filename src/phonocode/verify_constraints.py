"""Static and checkpoint constraint validator for zero-gradient PhonoCode WSP runs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

from phonocode.constants import (
    ALLOWED_BASE_FILES,
    DEFAULT_EVAL_PATH,
    DEFAULT_RUNNER_PATH,
    EDITABLE_WEIGHT_FILES,
    FORBIDDEN_AST_SYMBOLS,
    IMMUTABLE_BASE_FILES,
    WEIGHT_FILE_EXTENSIONS,
)
from phonocode.interfaces import ConstraintReport
from phonocode.runner import find_multilingual_violations

_LORA_TOKEN_RE = re.compile(
    r"(?:^|_)[Ll][Oo][Rr][Aa](?:$|_)|LoRA|Lora[A-Z]|[Ll][Oo][Rr][Aa](?:config|linear|adapter|layer|model)"
)


def compute_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_forbidden_token(name: str) -> str | None:
    """Check whether a Python identifier or module segment matches a forbidden symbol."""
    lowered = name.lower()
    if lowered == "backward":
        return "backward"
    if lowered == "peft" or "peft" in lowered.split("_") or lowered.startswith("peft"):
        return "peft"
    if "peft" in lowered and ("model" in lowered or "config" in lowered or "lora" in lowered):
        return "peft"
    if "espeak" in lowered:
        return "espeak"
    if "phonemizer" in lowered:
        return "phonemizer"
    if "indicxlit" in lowered or "indic_xlit" in lowered:
        return "IndicXlit"
    if _LORA_TOKEN_RE.search(name):
        return "LoRA"
    return None


def _matches_forbidden_dotted(dotted: str) -> str | None:
    """Check whether a dotted path (e.g. torch.autograd.grad) matches a forbidden symbol."""
    parts = [p for p in dotted.split(".") if p]
    if len(parts) >= 2 and parts[0] == "torch" and parts[1] == "autograd":
        return "torch.autograd"
    if len(parts) >= 2 and parts[0] == "torch" and parts[1] == "optim":
        return "torch.optim"
    for part in parts:
        hit = _matches_forbidden_token(part)
        if hit is not None:
            return hit
    return None


def _extract_attr_chain(node: ast.AST) -> list[str] | None:
    """Return dotted parts for a pure Name/Attribute chain, or None if rooted elsewhere."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


class _ForbiddenSymbolVisitor(ast.NodeVisitor):
    """AST visitor rejecting gradient/training, LoRA/PEFT, and external G2P/transliteration."""

    def __init__(self, script_path: Path) -> None:
        self.script_path = script_path
        self.violations: list[str] = []
        self.module_aliases: dict[str, str] = {}

    def _record(self, lineno: int, symbol: str, detail: str) -> None:
        self.violations.append(
            f"Forbidden AST symbol '{symbol}' in {self.script_path}:{lineno} ({detail})"
        )

    def _resolve_chain(self, parts: list[str]) -> str:
        if parts and parts[0] in self.module_aliases:
            resolved_root = self.module_aliases[parts[0]]
            return ".".join([resolved_root, *parts[1:]])
        return ".".join(parts)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            target_name = alias.name
            local_name = alias.asname or target_name.split(".")[0]
            self.module_aliases[local_name] = target_name

            hit = _matches_forbidden_dotted(target_name)
            if hit is not None:
                self._record(node.lineno, hit, f"import {target_name}")
            elif alias.asname:
                alias_hit = _matches_forbidden_token(alias.asname)
                if alias_hit is not None:
                    self._record(node.lineno, alias_hit, f"import alias '{alias.asname}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if mod:
            mod_hit = _matches_forbidden_dotted(mod)
            if mod_hit is not None:
                self._record(node.lineno, mod_hit, f"from {mod} import ...")

        for alias in node.names:
            full_path = f"{mod}.{alias.name}" if mod else alias.name
            local_name = alias.asname or alias.name
            self.module_aliases[local_name] = full_path

            full_hit = _matches_forbidden_dotted(full_path)
            if full_hit is not None:
                self._record(node.lineno, full_hit, f"from {mod} import {alias.name}")
            elif alias.asname:
                alias_hit = _matches_forbidden_token(alias.asname)
                if alias_hit is not None:
                    self._record(node.lineno, alias_hit, f"import alias '{alias.asname}'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "backward":
            self._record(node.lineno, "backward", f"attribute '.{node.attr}'")
        else:
            attr_hit = _matches_forbidden_token(node.attr)
            if attr_hit is not None:
                self._record(node.lineno, attr_hit, f"attribute '.{node.attr}'")

        chain = _extract_attr_chain(node)
        if chain is not None:
            resolved = self._resolve_chain(chain)
            chain_hit = _matches_forbidden_dotted(resolved)
            if chain_hit is not None:
                self._record(node.lineno, chain_hit, f"attribute access '{resolved}'")

        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.module_aliases:
            resolved = self.module_aliases[node.id]
            alias_hit = _matches_forbidden_dotted(resolved)
            if alias_hit is not None:
                self._record(node.lineno, alias_hit, f"reference '{node.id}' -> '{resolved}'")
                self.generic_visit(node)
                return

        hit = _matches_forbidden_token(node.id)
        if hit is not None:
            self._record(node.lineno, hit, f"name reference '{node.id}'")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        hit = _matches_forbidden_token(node.name)
        if hit is not None:
            self._record(node.lineno, hit, f"class definition '{node.name}'")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        hit = _matches_forbidden_token(node.name)
        if hit is not None:
            self._record(node.lineno, hit, f"function definition '{node.name}'")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        hit = _matches_forbidden_token(node.name)
        if hit is not None:
            self._record(node.lineno, hit, f"async function definition '{node.name}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Catch dynamic imports, getattr(..., "backward"), or subprocess calls to espeak.
        func_chain = _extract_attr_chain(node.func)
        resolved_func = self._resolve_chain(func_chain) if func_chain else ""

        dynamic_import_funcs = {
            "__import__",
            "importlib.import_module",
            "builtins.__import__",
        }
        dynamic_attr_funcs = {"getattr", "builtins.getattr"}
        shell_funcs = {
            "os.system",
            "os.popen",
            "subprocess.run",
            "subprocess.Popen",
            "subprocess.call",
            "subprocess.check_call",
            "subprocess.check_output",
        }

        if resolved_func in dynamic_import_funcs and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                hit = _matches_forbidden_dotted(arg0.value)
                if hit is not None:
                    self._record(node.lineno, hit, f"dynamic import '{arg0.value}'")

        if resolved_func in dynamic_attr_funcs and len(node.args) >= 2:
            arg1 = node.args[1]
            if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                hit = _matches_forbidden_dotted(arg1.value)
                if hit is not None:
                    self._record(node.lineno, hit, f"dynamic getattr '{arg1.value}'")

        if resolved_func in shell_funcs:
            for arg in node.args:
                strings: list[str] = []
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    strings.append(arg.value)
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    for elt in arg.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            strings.append(elt.value)
                for text in strings:
                    for token in re.split(r"[\s/\\]+", text):
                        hit = _matches_forbidden_token(token)
                        if hit is not None:
                            self._record(node.lineno, hit, f"shell invocation '{text}'")
                            break

        self.generic_visit(node)


def check_edit_script_ast(edit_script: str | Path) -> list[str]:
    """Statically parse a Python edit script and return any WSP AST violations."""
    script_path = Path(edit_script)
    if not script_path.is_file():
        return [f"Edit script does not exist: {script_path}"]

    try:
        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(script_path))
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        return [f"Failed to parse edit script '{script_path}': {exc}"]

    visitor = _ForbiddenSymbolVisitor(script_path)
    visitor.visit(tree)

    # Deduplicate while preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for v in visitor.violations:
        if v not in seen:
            seen.add(v)
            deduped.append(v)
    return deduped


def _load_expected_hashes(
    expected_hashes: str | Path | dict[str, str] | None,
) -> tuple[dict[str, str], list[str]]:
    if expected_hashes is None:
        return {}, []
    if isinstance(expected_hashes, dict):
        return {str(k): str(v).strip().lower() for k, v in expected_hashes.items()}, []

    path = Path(expected_hashes)
    if not path.is_file():
        return {}, [f"Expected hashes JSON file does not exist: {path}"]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, [f"Failed to parse expected hashes JSON '{path}': {exc}"]

    if not isinstance(raw, dict):
        return {}, [f"Expected hashes JSON must be an object mapping filename -> sha256: {path}"]

    return {str(k): str(v).strip().lower() for k, v in raw.items()}, []


def _check_directory_files(ckpt_dir: Path, label: str) -> list[str]:
    violations: list[str] = []
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return [f"{label} directory does not exist or is not a directory: {ckpt_dir}"]

    for v in find_multilingual_violations(ckpt_dir):
        violations.append(f"[{label}] {v}")

    for item in sorted(ckpt_dir.iterdir()):
        if not item.is_file():
            continue
        if item.suffix.lower() in WEIGHT_FILE_EXTENSIONS and item.name not in ALLOWED_BASE_FILES:
            violations.append(
                f"[{label}] Unexpected non-pinned weight file '{item.name}' in {ckpt_dir}"
            )
        if "tokenizer" in item.name.lower() and item.name != "tokenizer.json":
            violations.append(
                f"[{label}] Unexpected non-pinned tokenizer file '{item.name}' in {ckpt_dir}"
            )

    for required in sorted(ALLOWED_BASE_FILES):
        if not (ckpt_dir / required).is_file():
            violations.append(f"[{label}] Missing required pinned file '{required}' in {ckpt_dir}")

    return violations


def _changed_mask(base_t: torch.Tensor, edited_t: torch.Tensor) -> torch.Tensor:
    if base_t.is_floating_point():
        return (base_t != edited_t) & ~(torch.isnan(base_t) & torch.isnan(edited_t))
    return base_t != edited_t


def verify_constraints_detailed(
    base_dir: str | Path,
    edited_dir: str | Path,
    edit_script: str | Path | None = None,
    *,
    runner_path: str | Path = DEFAULT_RUNNER_PATH,
    eval_path: str | Path | None = DEFAULT_EVAL_PATH,
    expected_hashes: str | Path | dict[str, str] | None = None,
    audio_prompt_path: str | Path | None = None,
    allow_prompt_override: bool = False,
    output_json: str | Path | None = None,
    _eval_path_explicit: bool = False,
) -> tuple[ConstraintReport, dict[str, Any]]:
    """Run all PhonoCode WSP constraint checks and return (ConstraintReport, full_json_payload)."""
    base_path = Path(base_dir)
    edited_path = Path(edited_dir)
    runner_file = Path(runner_path)
    eval_file = Path(eval_path) if eval_path is not None else None

    violations: list[str] = []
    checked_files: list[str] = []

    # Official WSP audio prompt guard (prevent prompt-based accent leakage).
    official_wsp_compliant = audio_prompt_path is None
    if audio_prompt_path is not None and not allow_prompt_override:
        violations.append(
            f"Official WSP constraint violation: --audio-prompt-path must be None "
            f"(got '{audio_prompt_path}'). Pass --allow-prompt-override only for "
            "secondary multi-speaker checks."
        )

    # Check (a): Directory pin + zero multilingual files + exact state_dict schema.
    violations.extend(_check_directory_files(base_path, "base_dir"))
    violations.extend(_check_directory_files(edited_path, "edited_dir"))

    # Check (b): Exact SHA-256 verification on immutable checkpoint files + runner/eval code.
    expected_map, hash_load_errors = _load_expected_hashes(expected_hashes)
    violations.extend(hash_load_errors)
    sha256_ok = len(hash_load_errors) == 0

    sha256_hashes: dict[str, Any] = {
        "base": {},
        "edited": {},
        "code": {},
    }
    lookup_hashes: dict[str, str] = {}

    for fname in sorted(IMMUTABLE_BASE_FILES):
        checked_files.append(fname)
        b_file = base_path / fname
        e_file = edited_path / fname
        b_hash = compute_sha256(b_file) if b_file.is_file() else None
        e_hash = compute_sha256(e_file) if e_file.is_file() else None
        sha256_hashes["base"][fname] = b_hash
        sha256_hashes["edited"][fname] = e_hash

        if b_hash is None or e_hash is None:
            sha256_ok = False
        else:
            lookup_hashes[fname] = e_hash
            lookup_hashes[str(e_file)] = e_hash
            if b_hash != e_hash:
                sha256_ok = False
                violations.append(
                    f"SHA-256 mismatch on immutable file '{fname}': "
                    f"base={b_hash} vs edited={e_hash}"
                )

    # Hash runner.py and eval_dev.py.
    checked_files.append(str(runner_file))
    if runner_file.is_file():
        runner_hash = compute_sha256(runner_file)
        sha256_hashes["code"][str(runner_file)] = runner_hash
        lookup_hashes[str(runner_file)] = runner_hash
        lookup_hashes[runner_file.name] = runner_hash
        lookup_hashes[DEFAULT_RUNNER_PATH] = runner_hash
    else:
        sha256_hashes["code"][str(runner_file)] = None
        sha256_ok = False
        violations.append(f"Runner file does not exist for SHA-256 check: {runner_file}")

    if eval_file is not None:
        checked_files.append(str(eval_file))
        eval_referenced_in_expected = any(
            k in {str(eval_file), eval_file.name, DEFAULT_EVAL_PATH} for k in expected_map
        )
        if eval_file.is_file():
            eval_hash = compute_sha256(eval_file)
            sha256_hashes["code"][str(eval_file)] = eval_hash
            lookup_hashes[str(eval_file)] = eval_hash
            lookup_hashes[eval_file.name] = eval_hash
            lookup_hashes[DEFAULT_EVAL_PATH] = eval_hash
        else:
            sha256_hashes["code"][str(eval_file)] = None
            if _eval_path_explicit or eval_referenced_in_expected:
                sha256_ok = False
                violations.append(f"Eval file does not exist for SHA-256 check: {eval_file}")

    # Verify against --expected-hashes when supplied.
    for key, expected_digest in expected_map.items():
        actual_digest = lookup_hashes.get(key)
        if actual_digest is None:
            candidate = Path(key)
            if candidate.is_file():
                actual_digest = compute_sha256(candidate)
                sha256_hashes["code"][key] = actual_digest
        if actual_digest is None:
            sha256_ok = False
            violations.append(f"Expected-hash target '{key}' could not be found")
        elif actual_digest.lower() != expected_digest.lower():
            sha256_ok = False
            violations.append(
                f"Expected SHA-256 mismatch for '{key}': "
                f"expected={expected_digest} vs actual={actual_digest}"
            )

    # Check (c): Static AST check on --edit-script.
    if edit_script is None:
        ast_ok = False
        violations.append("Missing --edit-script for mandatory static AST check")
    else:
        checked_files.append(str(edit_script))
        ast_violations = check_edit_script_ast(edit_script)
        ast_ok = len(ast_violations) == 0
        violations.extend(ast_violations)

    # Check (a) weight schema & Check (d) exact perturbation norms and sparsity.
    total_param_count = 0
    changed_param_count = 0
    overall_l2_sq = 0.0
    overall_linf = 0.0

    layer_norms: dict[str, dict[str, float]] = {}
    layers_detail: dict[str, dict[str, Any]] = {}

    # Detect key collisions across editable files so layer names remain unambiguous.
    loaded_pairs: list[tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    key_counts: dict[str, int] = {}

    for fname in sorted(EDITABLE_WEIGHT_FILES):
        checked_files.append(fname)
        b_file = base_path / fname
        e_file = edited_path / fname
        if not b_file.is_file() or not e_file.is_file():
            continue

        try:
            base_sd = load_safetensors(str(b_file), device="cpu")
        except Exception as exc:
            violations.append(f"Failed to load base '{fname}': {exc}")
            continue
        try:
            edited_sd = load_safetensors(str(e_file), device="cpu")
        except Exception as exc:
            violations.append(f"Failed to load edited '{fname}': {exc}")
            continue

        base_keys = set(base_sd.keys())
        edited_keys = set(edited_sd.keys())
        if base_keys != edited_keys:
            missing = sorted(base_keys - edited_keys)
            extra = sorted(edited_keys - base_keys)
            violations.append(
                f"state_dict key mismatch in '{fname}': missing={missing}, extra={extra}"
            )

        for k in base_keys & edited_keys:
            key_counts[k] = key_counts.get(k, 0) + 1
        loaded_pairs.append((fname, base_sd, edited_sd))

    for fname, base_sd, edited_sd in loaded_pairs:
        for key in sorted(set(base_sd.keys()) & set(edited_sd.keys())):
            base_t = base_sd[key]
            edited_t = edited_sd[key]

            schema_mismatch = False
            if base_t.shape != edited_t.shape:
                violations.append(
                    f"Tensor shape mismatch in '{fname}' key '{key}': "
                    f"base={tuple(base_t.shape)} vs edited={tuple(edited_t.shape)}"
                )
                schema_mismatch = True
            if base_t.dtype != edited_t.dtype:
                violations.append(
                    f"Tensor dtype mismatch in '{fname}' key '{key}': "
                    f"base={base_t.dtype} vs edited={edited_t.dtype}"
                )
                schema_mismatch = True
            if schema_mismatch:
                continue

            numel = int(base_t.numel())
            mask = _changed_mask(base_t, edited_t)
            changed = int(mask.sum().item())

            if numel > 0:
                diff = edited_t.to(torch.float64) - base_t.to(torch.float64)
                l2_val = float(torch.linalg.vector_norm(diff, ord=2).item())
                linf_val = float(diff.abs().max().item())
                sparsity = float(1.0 - (changed / numel))
            else:
                l2_val = 0.0
                linf_val = 0.0
                sparsity = 1.0

            total_param_count += numel
            changed_param_count += changed
            overall_l2_sq += l2_val * l2_val
            if linf_val > overall_linf:
                overall_linf = linf_val

            layer_name = f"{fname}::{key}" if key_counts.get(key, 0) > 1 else key
            layer_norms[layer_name] = {
                "total_params": float(numel),
                "changed_params": float(changed),
                "l2_norm": l2_val,
                "linf_norm": linf_val,
                "sparsity": sparsity,
            }
            layers_detail[layer_name] = {
                "file": fname,
                "tensor_key": key,
                "shape": list(base_t.shape),
                "dtype": str(base_t.dtype),
                "total_params": numel,
                "changed_params": changed,
                "l2_norm": l2_val,
                "linf_norm": linf_val,
                "sparsity": sparsity,
            }

    overall_l2 = math.sqrt(overall_l2_sq)
    overall_sparsity = (
        float(1.0 - (changed_param_count / total_param_count))
        if total_param_count > 0
        else 1.0
    )

    report = ConstraintReport(
        passed=(len(violations) == 0 and sha256_ok and ast_ok),
        base_dir=str(base_path),
        edited_dir=str(edited_path),
        checked_files=tuple(checked_files),
        violations=tuple(violations),
        sha256_verified=sha256_ok,
        ast_verified=ast_ok,
        changed_param_count=changed_param_count,
        sparsity_ratio=overall_sparsity,
        layer_norms=layer_norms,
    )

    payload: dict[str, Any] = report.to_dict()
    payload.update(
        {
            "total_param_count": total_param_count,
            "overall_l2_norm": overall_l2,
            "overall_linf_norm": overall_linf,
            "official_wsp_compliant": official_wsp_compliant,
            "audio_prompt_path": str(audio_prompt_path) if audio_prompt_path is not None else None,
            "edit_script": str(edit_script) if edit_script is not None else None,
            "forbidden_ast_symbols": list(FORBIDDEN_AST_SYMBOLS),
            "sha256_hashes": sha256_hashes,
            "layers": layers_detail,
        }
    )

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return report, payload


def verify_constraints(
    base_dir: str | Path,
    edited_dir: str | Path,
    edit_script: str | Path | None = None,
    *,
    runner_path: str | Path = DEFAULT_RUNNER_PATH,
    eval_path: str | Path | None = DEFAULT_EVAL_PATH,
    expected_hashes: str | Path | dict[str, str] | None = None,
    audio_prompt_path: str | Path | None = None,
    allow_prompt_override: bool = False,
    output_json: str | Path | None = None,
) -> ConstraintReport:
    """Validate all PhonoCode WSP constraints and return a ``ConstraintReport``."""
    eval_explicit = eval_path != DEFAULT_EVAL_PATH
    report, _ = verify_constraints_detailed(
        base_dir=base_dir,
        edited_dir=edited_dir,
        edit_script=edit_script,
        runner_path=runner_path,
        eval_path=eval_path,
        expected_hashes=expected_hashes,
        audio_prompt_path=audio_prompt_path,
        allow_prompt_override=allow_prompt_override,
        output_json=output_json,
        _eval_path_explicit=eval_explicit,
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify PhonoCode monolingual Chatterbox and zero-gradient WSP constraints."
    )
    parser.add_argument(
        "--base-dir",
        required=True,
        help="Path to frozen monolingual ResembleAI/chatterbox base checkpoint directory.",
    )
    parser.add_argument(
        "--edited-dir",
        required=True,
        help="Path to candidate WSP-edited checkpoint directory.",
    )
    parser.add_argument(
        "--edit-script",
        required=True,
        help="Path to Python script that generated the edit (statically AST-checked).",
    )
    parser.add_argument(
        "--runner-path",
        default=DEFAULT_RUNNER_PATH,
        help=f"Path to runner module for SHA-256 verification (default: {DEFAULT_RUNNER_PATH}).",
    )
    parser.add_argument(
        "--eval-path",
        default=None,
        help=f"Path to eval harness for SHA-256 verification (default: {DEFAULT_EVAL_PATH}).",
    )
    parser.add_argument(
        "--expected-hashes",
        default=None,
        help="Optional JSON file mapping filenames/paths to expected SHA-256 hex digests.",
    )
    parser.add_argument(
        "--audio-prompt-path",
        default=None,
        help="Audio prompt path used for synthesis; MUST be omitted/None for official WSP runs.",
    )
    parser.add_argument(
        "--allow-prompt-override",
        action="store_true",
        help="Allow non-None --audio-prompt-path for secondary multi-speaker checks only.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write full JSON constraint report (including layers map).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    eval_explicit = args.eval_path is not None
    effective_eval_path = args.eval_path if eval_explicit else DEFAULT_EVAL_PATH

    report, payload = verify_constraints_detailed(
        base_dir=args.base_dir,
        edited_dir=args.edited_dir,
        edit_script=args.edit_script,
        runner_path=args.runner_path,
        eval_path=effective_eval_path,
        expected_hashes=args.expected_hashes,
        audio_prompt_path=args.audio_prompt_path,
        allow_prompt_override=args.allow_prompt_override,
        output_json=args.output_json,
        _eval_path_explicit=eval_explicit,
    )

    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
