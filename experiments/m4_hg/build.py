"""Scratch-only checkpoint materialization and matched controls, before any evaluation.

Adapted from the M1 build helper. Pin-check every base file and independently
hash the copied files, because the schema verifier alone does not hash them.
"""
import ast
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.m4_hg.worker import ROOT
from phonocode.constants import FORBIDDEN_AST_SYMBOLS, IMMUTABLE_BASE_FILES

SCRIPT = Path("edits/m4_homographs/apply_m4_hg.py")
RANDOM = Path("baselines/random_edit_control.py")
RECIPE = Path("experiments/m4_hg/construct.py")
PIN = Path("config/model_pin.json")
CHECKPOINTS = ROOT / "checkpoints"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def cli(*args):
    proc = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-700:] + proc.stderr[-1800:])
    return proc.stdout


def changed(report):
    return {k: v for k, v in report["layers"].items() if v["changed_params"]}


def audit_script(script):
    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Name)):
            source = ast.unparse(node)
            if any(x.lower() in source.lower() for x in FORBIDDEN_AST_SYMBOLS):
                raise ValueError(source)
    return digest(script)


def check_name(name):
    if not re.fullmatch(r"m4_[a-z0-9_]+", name):
        raise ValueError(name)
    return name


@torch.inference_mode()
def write_edits(base, target, edits):
    if not edits or not set(edits) <= {"t3_cfg.safetensors", "s3gen.safetensors"}:
        raise ValueError("Expected editable checkpoint files")
    target.mkdir()
    for filename in json.loads(PIN.read_text())["files"]:
        if filename not in edits:
            shutil.copyfile(base / filename, target / filename)
            continue
        state = load_file(str(base / filename), device="cpu")
        for name, axis, indices, values in edits[filename]:
            if axis not in (0, 1) or state[name].ndim != 2 or not values.isfinite().all():
                raise ValueError(name)
            state[name].index_copy_(axis, torch.tensor(indices), values.to(state[name]))
        save_file(state, str(target / filename))


@torch.inference_mode()
def main(backend, payload, out):
    import runpy

    base = backend.base_model_dir
    exp = check_name(out.name)
    target = CHECKPOINTS / exp
    CHECKPOINTS.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    source = payload.get("control_for")
    cfg = payload.get("config", {})
    script = RANDOM if source else RECIPE if cfg else SCRIPT
    audit = {"script": str(script), "script_sha256": audit_script(script), "config": cfg}
    pin = json.loads(PIN.read_text())["sha256"]
    for f, sha in pin.items():
        if digest(base / f) != sha:
            raise ValueError("Invalid base digest for " + f)
    if source:
        reference = json.loads((ROOT / "runs" / check_name(source) / "constraints.json").read_text())
        if not reference["passed"]:
            raise ValueError("Unverified control source")
        meta = out / "matched_layers.json"
        meta.write_text(json.dumps({"layers": changed(reference)}, indent=2))
        cli(script, "--base-dir", base, "--output-dir", target,
            "--metadata", meta, "--seed", "1337")
        shutil.copyfile(target / "control_metadata.json", out / "control_metadata.json")
        audit.update(control_for=source, seed=1337)
    elif cfg:
        construct = runpy.run_module("experiments.m4_hg.construct")["construct"]
        edits, note = construct(backend, cfg)
        write_edits(base, target, edits)
        audit["construction"] = note
    else:
        cli(script, "--base-dir", base, "--output-dir", target)
    report = out / "constraints.json"
    cli("-m", "phonocode.verify_constraints", "--base-dir", base, "--edited-dir", target,
        "--output-json", report)
    r = json.loads(report.read_text())
    if not r["passed"] or not changed(r):
        raise ValueError("No verified perturbation")
    if source:
        if changed(reference).keys() != changed(r).keys():
            raise ValueError("Layer mismatch")
        for key, v in changed(reference).items():
            obs = r["layers"][key]
            if (obs["changed_params"] != v["changed_params"] or
                    not math.isclose(obs["l2_norm"], v["l2_norm"], rel_tol=1e-5)):
                raise ValueError(f"Unmatched control in {key}")
    audit["layers"] = changed(r)
    audit["sha256"] = {f: digest(target / f) for f in pin}
    audit["immutable_sha256"] = {f: audit["sha256"][f] for f in sorted(IMMUTABLE_BASE_FILES)}
    for f in pin:
        if f not in {v["file"] for v in changed(r).values()} and audit["sha256"][f] != pin[f]:
            raise ValueError(f"Unexpected change in {f}")
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return {"checkpoint": str(target), "changed": r["changed_param_count"],
            "l2": r["overall_l2_norm"]}
