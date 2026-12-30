"""S3Gen microscope on matched-length, seed-matched real T3 sequences."""
import json
import torch
from probes.inspect_s3gen import inspect_s3gen
from phonocode.decoding import seed_everything
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend, payload, out):
    model = backend._runner.model
    traces = json.loads((ROOT/"runs"/"m1_trace_aligned"/"trace.json").read_text())
    pairs = []
    for a,b in [("weak","strong"),("face","dress"),("goat","thought"),("quick","paced")]:
        x,y = traces[a]["tokens"], traces[b]["tokens"]
        n = min(len(x),len(y))
        pairs.append({"id":a+"_"+b,"a":torch.tensor([x[:n]]),"b":torch.tensor([y[:n]])})

    def forward(mod, tokens):
        seed_everything(1337)
        return mod.inference(speech_tokens=tokens, ref_dict=model.conds.gen)

    reports = []
    for pair in pairs:
        summary = inspect_s3gen(model.s3gen, [pair], forward_fn=forward,
                                target_submodules=payload.get("modules"), output_dir=out/pair["id"])
        reports.append(summary["num_blocks_probed"])
    return {"blocks":reports}
