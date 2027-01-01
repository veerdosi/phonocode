"""Evaluate a proposed detector on frozen states. No weights or activations are written."""
import json
import runpy

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import VOWEL, inputs, observations, replay


@torch.inference_mode()
def main(backend, payload, out):
    plan = runpy.run_module("experiments.m4_hg.construct")["plan"]
    layer, idx, gate, up, down, note = plan(backend, payload["config"])
    result = {"layer": layer, "units": idx, "params": note,
              "norms": [float(p.norm()) for p in (gate, up, down)], "responses": {}}
    items = observations()
    if payload.get("history"):
        items["feedback"] = observations([payload["history"]])["M4_02"]
    for k, obs in items.items():
        x = inputs(obs, backend.device)
        raw = replay(backend._runner.model.t3, x, [layer])[0][layer].double()
        first = obs["first"]
        g = F.silu(raw @ gate.T) * (raw @ up.T)
        y = g @ down.T
        mag = y.norm(dim=-1)
        sp = mag[0, first:].clone()
        t = VOWEL.get("M4_02" if k == "feedback" else k)
        near = []
        if t is not None:
            near = sp[t-2:t+4].tolist()
            sp[t-2:t+4] = 0
        result["responses"][k] = dict(near=[round(s,3) for s in near],
                top=[int(sp.argmax()), round(float(sp.max()),3)],
                rms=round(float(sp.square().mean().sqrt()),4),
                prompt=round(float(mag[:,:first].max()),3),
                null=round(float(mag[1,first:].max()),3))
    (out / "selectivity.json").write_text(json.dumps(result, indent=2))
    return note
