"""Read-only T3 measurements on natural monolingual and code-switched prompts."""
import json

import torch

from experiments.m4_hg.trace import CACHE
from experiments.m4_hg.worker import ROOT


def observations(sets=("m4_trace", "m4_cal")):
    obs = {}
    for folder in sets:
        rows = json.loads((ROOT / "runs" / folder / "trace.json").read_text())
        for name, data in rows.items():
            obs[name] = {**data, "source": CACHE / folder / (name + ".pt")}
    return obs


def inputs(record, device):
    return torch.load(record["source"], weights_only=True, map_location=device)


@torch.inference_mode()
def replay(t3, x, layers, mode="mlp"):
    """No generation and no interventions. Read inputs to existing matrices."""
    collected, handles = {}, []

    def read(i):
        def capture(mod, args, output):
            collected[i] = args[0].detach().clone()
        return capture

    try:
        for i in layers:
            block = t3.tfmr.layers[i]
            module = {"mlp": block.mlp.gate_proj, "out": block.mlp.down_proj,
                      "attn": block.self_attn.o_proj, "value": block.self_attn.v_proj}[mode]
            handles.append(module.register_forward_hook(read(i)))
        y = t3.tfmr(inputs_embeds=x, output_hidden_states=True, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return collected, y.hidden_states


def project_off(x, protected, tol=1e-6):
    basis = torch.stack(protected).double()
    _, s, v = torch.linalg.svd(basis, full_matrices=False)
    u = v[s > tol * s[0]]
    return x.double() - (x.double() @ u.T) @ u


# Hand-reviewed first vowel decisions, 25 Hz. S1/S2 are diagnostic-only.
VOWEL = {"M4_01": 73, "M4_02": 23, "S1E": 6, "S1H": 14, "S2E": 13, "S2H": 13,
         "h1": 15, "h2": 10, "h3": 12, "e1": 13, "e2": 15, "e3": 13, "eng": 14,
         "face": 16, "price": 15, "dress": 15, "front": 10, "nasal": 9,
         "open": 17, "end": 5, "decoy": 16, "negative": 26}
EN = ("M4_01", "e2", "e3", "eng", "face")
HI = ("M4_02", "h1", "h2", "h3")


def center(x, examples, offsets):
    return torch.stack([x[k][VOWEL[k] + i] for k in examples for i in offsets]).mean(0)


def contrast(x, positive, negative, offsets=(-1, 0, 1)):
    return center(x, positive, offsets) - center(x, negative, offsets)
