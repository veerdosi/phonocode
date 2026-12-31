"""Fixed entry point for Option B M1 probe RPCs. No hooks during evaluation."""
import runpy
from pathlib import Path

ROOT = Path("/scratch/users/ntu/veer001/phonocode")


def run(backend, payload, out):
    operation = payload["operation"]
    if operation not in {
        "acoustic",
        "build",
        "burst",
        "check",
        "closure",
        "comparison",
        "condition",
        "coordinates",
        "diagnose",
        "directions",
        "flat",
        "flow_axis",
        "flow_features",
        "flow_gates",
        "flow_values",
        "gates",
        "identity",
        "lens",
        "measure",
        "native",
        "nucleus",
        "pivot",
        "refine",
        "replicate",
        "rhythm",
        "screen_ci",
        "selectivity",
        "spectral",
        "spectral_axis",
        "subspaces",
        "tap_key",
        "tempo",
        "text_basis",
        "text_units",
        "timing",
        "trace",
        "trajectory",
        "transfer",
        "trial",
        "vowel_selectivity",
        "word_motion",
    }:
        raise ValueError(operation)
    fn = runpy.run_module("experiments.m1." + operation)["main"]
    return fn(backend, payload, out)
