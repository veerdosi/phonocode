"""Fixed entry point for Option B M1 probe RPCs. No hooks during evaluation."""
import runpy
from pathlib import Path

ROOT = Path("/scratch/users/ntu/veer001/phonocode")


def run(backend, payload, out):
    operation = payload["operation"]
    if operation not in {"gates", "timing", "trajectory", "trial", "lens", "trace", "build", "diagnose", "acoustic", "check"}:
        raise ValueError(operation)
    fn = runpy.run_module("experiments.m1." + operation)["main"]
    return fn(backend, payload, out)
