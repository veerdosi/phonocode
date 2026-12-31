"""Can the frozen codebook isolate the moving parts of FACE and GOAT?

Use the hand-inspected central 32 ms of isolated vowel pairs to define
prototypes. Score the unmodified static codebook, then check the response
on separate connected sentences and held steady vowels before any edits.
"""
import json

import torch
from torch.nn.functional import normalize

from experiments.m1.worker import ROOT

# Code indices and their LPC trajectories are in m1_lpc/trajectory.json.
# Avoid ambiguous or implausible LPC frames. Keep early and late distinct.
GROUPS = {
    "front_open": (2298, 8, 89, 2192, 2303, 2384, 2276, 116, 2195, 35),
    "front_mid": (359, 467, 2204, 440, 143, 287, 278),
    "front_close": (386, 4850, 350, 620, 2492, 2897, 2663, 1124, 1043, 314, 5093, 377, 1115),
    "back_open": (353, 272, 56, 29, 110, 137, 380, 2567, 32, 389, 2576, 2495),
    "back_mid": (704, 2891, 2333, 2819, 5015, 5087, 4772, 4844, 2585),
    "back_close": (641, 2912, 5096, 5827, 5095, 5830, 5098, 2828, 5094),
    "fleece": (80, 5021, 4859, 5750, 5749, 2753, 971, 2834, 4940, 4913, 4751, 2591, 2807, 395, 476),
    "goose": (4452, 4598, 233, 887, 2099, 152, 884, 1046, 1370, 2342, 158, 1127, 2018, 3557),
    "dress": (2573, 218, 2222, 4433, 62, 59),
    "round": (470, 2915, 5102, 2900, 4600, 5092, 716, 653),
}


def isolate(head, emb, flow, width=64, margin=.01):
    # Cosine agreement in the three frozen input and output dictionaries.
    matrices = []
    for w in (head, emb, flow):
        w = w[:6561].float()
        matrices.append(normalize(w-w.mean(0)))
    codes = normalize(torch.cat(matrices,1))
    centers = torch.stack([codes[list(ids)].mean(0) for ids in GROUPS.values()])
    sim = codes @ normalize(centers).T
    val, idx = sim.topk(2,dim=1)
    subsets = {}
    for j,key in enumerate(GROUPS):
        candidates = (idx[:,0]==j) & ((val[:,0]-val[:,1])>=margin)
        order = sim[:,j].argsort(descending=True)
        subsets[key] = order[candidates[order]][:width].tolist()
    return subsets


@torch.inference_mode()
def main(backend, payload, out):
    m = backend._runner.model
    tables = m.t3.speech_head.weight, m.t3.speech_emb.weight, m.s3gen.flow.input_embedding.weight
    samples = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        samples.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    report = []
    for width,margin in [(32,.0),(64,.01),(128,.0)]:
        regions = isolate(*tables,width,margin)
        mapping = {i:k for k,indices in regions.items() for i in indices if k.endswith(("open","close"))}
        hits = {key:[(i,t,mapping[t]) for i,t in enumerate(s["tokens"]) if t in mapping]
                for key,s in samples.items()}
        report.append(dict(width=width,margin=margin,regions=regions,hits=hits))
    (out/"regions.json").write_text(json.dumps(report,ensure_ascii=False))
    return {"reports":len(report)}
