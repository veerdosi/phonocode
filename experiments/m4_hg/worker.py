"""Single-accelerator RPC entry point. Only whitelisted probe tasks may run."""
import runpy
from pathlib import Path

ROOT = Path("/scratch/users/ntu/veer001/phonocode")


def run(backend, payload, out):
    operation = payload["operation"]
    if operation not in {
        "acoustics", "address", "aliases", "alignment", "attention", "binding",
        "build", "check", "code_axis", "code_trace", "comparison", "continuation",
        "convolution", "diagnose", "evaluate", "export", "flow", "geometry",
        "inventory", "readout", "rebuild", "relay", "response", "routing",
        "segments", "selectivity", "sequence", "support", "trace", "trial",
    }:
        raise ValueError(operation)
    if backend.loaded_weights != "base":
        raise RuntimeError("Start with the frozen base")
    return runpy.run_module("experiments.m4_hg." + operation)["main"](backend, payload, out)
