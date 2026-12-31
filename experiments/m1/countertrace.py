"""Trace verified static checkpoints on new contrasts, separately from evaluation."""
import json
import runpy

from experiments.m1.diagnose import verified_weights
from experiments.m1.worker import ROOT


def main(backend,payload,out):
    examples = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected","m1_coronals"):
        examples.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    lines = {k:examples[k]["text"] for k in payload["lines"]}
    probe = runpy.run_module("experiments.m1.trace")["main"]
    with verified_weights(backend,payload["checkpoint"]):
        result = probe(backend,{"lines":lines},out)
    return {**result,"checkpoint":payload["checkpoint"]}
