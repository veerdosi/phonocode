"""Fixed entry point for Option B M1 probe RPCs. No hooks during evaluation."""
import runpy
from pathlib import Path

ROOT = Path("/scratch/users/ntu/veer001/phonocode")


def run(backend, payload, out):
    operation = payload["operation"]
    if operation not in {
        "acoustic",
        "acoustic_export",
        "acoustic_keys",
        "build",
        "burst",
        "check",
        "check_implementation",
        "closure",
        "comparison",
        "condition",
        "coordinates",
        "coronal_axis",
        "countertrace",
        "diagnose",
        "directions",
        "envelope",
        "flat",
        "focus",
        "flow_axis",
        "flow_features",
        "flow_gates",
        "flow_values",
        "gates",
        "height",
        "identity",
        "lens",
        "measure",
        "native",
        "nucleus",
        "pivot",
        "prosody",
        "refine",
        "register",
        "release",
        "replicate",
        "rhythm",
        "screen_ci",
        "selectivity",
        "specificity",
        "spectral",
        "spectral_axis",
        "stress",
        "subspaces",
        "tap_key",
        "tempo",
        "ternary",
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
