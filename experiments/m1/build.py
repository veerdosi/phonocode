"""Construct verified scratch-only checkpoints and parameter-matched controls."""
import ast
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

from phonocode.constants import FORBIDDEN_AST_SYMBOLS, IMMUTABLE_BASE_FILES
from experiments.m1.worker import ROOT

SCRIPT = Path("edits/m1_accent/apply_m1.py")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def cli(*args):
    p = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stdout[-800:] + p.stderr[-1800:]))
    return p.stdout


def changed(report):
    return {k:v for k,v in report["layers"].items() if v["changed_params"]}


def audit_script(script):
    tree = ast.parse(script.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Name)):
            source = ast.unparse(node)
            if any(x.lower() in source.lower() for x in FORBIDDEN_AST_SYMBOLS):
                raise ValueError(source)
    return digest(script)


def main(backend, payload, out):
    base = backend.base_model_dir
    store = ROOT / "checkpoints"
    exp = out.name
    if not re.fullmatch("m1_[a-z0-9_]+", exp):
        raise ValueError(exp)
    target = store / exp
    store.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    source = payload.get("control_for")
    script = Path("experiments/m1/variants.py") if payload.get("config") else SCRIPT
    if source:
        script = Path("baselines/random_edit_control.py")
    audit = {"script":str(script),"script_sha256":audit_script(script), "config":payload.get("config", {})}
    if source:
        if not re.fullmatch("m1_[a-z0-9_]+", source):
            raise ValueError(source)
        reference = json.loads((ROOT / "runs" / source / "constraints.json").read_text())
        meta = out / "matched_layers.json"
        meta.write_text(json.dumps({"layers":changed(reference)}, indent=2))
        cli(script, "--base-dir", base, "--output-dir", target,
            "--metadata", meta, "--seed", "1337")
        shutil.copyfile(target / "control_metadata.json", out / "control_metadata.json")
        audit["control_for"] = source
        audit["seed"] = 1337
    else:
        args = ["--config",json.dumps(audit["config"])] if audit["config"] else []
        cli(script, "--base-dir", base, "--output-dir", target, *args)
    report = out / "constraints.json"
    cli("-m", "phonocode.verify_constraints", "--base-dir",base,"--edited-dir",target,
        "--output-json",report)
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
    audit["immutable_sha256"] = {}
    for f in sorted(IMMUTABLE_BASE_FILES):
        sha = digest(target/f)
        if sha != digest(base/f):
            raise ValueError(f)
        audit["immutable_sha256"][f] = sha
    audit["layers"] = changed(r)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    return {"checkpoint": str(target), "changed":r["changed_param_count"],
            "l2": r["overall_l2_norm"]}
