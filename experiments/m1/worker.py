"""Fixed entry point for Option B M1 probe RPCs. No hooks during evaluation."""
import runpy
from pathlib import Path

ROOT = Path("/scratch/users/ntu/veer001/phonocode")


def run(backend, payload, out):
    operation = payload["operation"]
    if operation not in {
        "acoustic",
        "build",
        "check",
        "comparison",
        "condition",
        "diagnose",
        "directions",
        "flow_axis",
        "flow_features",
        "gates",
        "identity",
        "measure",
        "native",
        "lens",
        "text_basis",
        "text_units",
        "timing",
        "trace",
        "trajectory",
        "trial",
    }:
        raise ValueError(operation)
    fn = runpy.run_module("experiments.m1." + operation)["main"]
    return fn(backend, payload, out)
