"""A post-selection check on six new ordinary English sentences."""
from contextlib import nullcontext

from experiments.m1.diagnose import verified_weights


def main(backend, payload, out):
    stats = {}
    for arm in ("base","m1_final","m1_random_control"):
        context = nullcontext() if arm=="base" else verified_weights(backend,arm)
        opts = {"output_dir":str(out/arm),"prompts_path":"experiments/m1/transfer.jsonl"}
        if arm!="base":
            opts.update(base_wav_dir=str(out/"base"/"wavs"),
                        baseline_metrics_path=str(out/"base"/"metrics.json"))
        with context:
            _,metrics = backend.eval_dev(opts)
        assert metrics["num_utterances"] == 6
        stats[arm] = metrics["overall"]["means"]
    return stats
