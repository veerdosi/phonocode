"""Repeat the harness's paired bootstrap with the matched control as reference."""
import json
from eval.bootstrap import compute_milestone_bootstrap_summary
from eval.eval_dev import SUMMARY_METRICS
from experiments.m1.worker import ROOT


def main(backend, payload, out):
    def rows(key):
        return list(map(json.loads,(ROOT/"runs"/key/"per_utterance.jsonl").read_text().splitlines()))
    candidate, control = rows("m1_final"), rows("m1_random_control")
    assert len(candidate) == len(control) == 48
    assert [r["id"] for r in candidate] == [r["id"] for r in control]
    contrast = compute_milestone_bootstrap_summary(candidate,control,SUMMARY_METRICS,n_resamples=2000,seed=42)
    paired = contrast["paired_vs_baseline"]
    assert paired and "delta_mean" in paired["per_milestone"]["M1_accent"]["whisper_en_wer"]
    (out/"vs_control.json").write_text(json.dumps(paired, indent=2))
    return {"count":len(candidate)}
