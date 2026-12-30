"""Compare offline conditional logits without sampling or modifying model activations."""
import json
import runpy
import numpy as np
import torch
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend, payload, out):
    folder = ROOT/"runs"/"m1_trace_aligned"
    trace = json.loads((folder/"trace.json").read_text())
    cache = np.load(folder/"lens.npz")
    script = runpy.run_path("edits/m1_accent/apply_m1.py")
    head = backend._runner.model.t3.speech_head.weight.detach().cpu()
    names = list(trace)
    inputs = torch.cat([torch.from_numpy(cache[n+"_head"]) for n in names])
    logits = inputs @ head.T
    groups = {}
    offset = 0
    for name in names:
        row = trace[name]
        for frame, p in row["phones"]:
            groups.setdefault(p,[]).append(offset+frame//2)
        offset += len(row["tokens"])+1
    result = []
    for c in payload["configs"]:
        state = {script["HEAD"]:head}
        script["transform"](state,{**script["DEFAULT"], **c})
        edited = inputs @ state[script["HEAD"]].T
        stops = list(script["STOPS"])
        tap = groups["ɾ"]
        mass = edited.softmax(-1)[:,stops].sum(-1)
        result.append({"config":c, "tap_to_stop":mass[tap].tolist(),
                       "pressure":(edited-logits)[tap,stops[0]].tolist(),
                       "other":{p:mass[ids].mean().item() for p,ids in groups.items() if mass[ids].mean()>.01},
                       "changed_top":(edited.argmax(-1)!=logits.argmax(-1)).sum().item()})
    (out/"lens.json").write_text(json.dumps(result, ensure_ascii=False))
    return {"configs": len(result)}
