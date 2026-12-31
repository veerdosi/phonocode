"""Check the effect of orthogonal phonetic guards on native tap features.

All scores are responses of isolated functions evaluated on frozen inputs.
No probe injects a state, changes parameters, or alters the inference graph.
"""
import json

import numpy as np
import torch
from torch.nn.functional import silu

from experiments.m1.coordinates import PROBES
from experiments.m1.selectivity import TEST
from experiments.m1.worker import ROOT

FEATURES = [(22,1113,1),(24,2205,-1),(25,2257,-1),(25,1117,-1),(25,1627,-.5)]


@torch.inference_mode()
def main(backend,payload,out):
    trace = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        trace.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    sub = np.load(ROOT/"worker"/"m1_probe_cache"/"subspaces.npz")
    data = np.load(ROOT/"worker"/"m1_probe_cache"/"coordinates.npz")
    labels = [(k,j) for k in PROBES for j in range(len(trace[k]["tokens"]))]
    events = {(k,i//2) for k in PROBES for i,p in trace[k]["phones"] if p=="ɾ"}
    observed = torch.tensor([k in ("weak","link") and (k,j) in events for k,j in labels])
    confirmed = torch.tensor([k in TEST and (k,j) in events for k,j in labels])
    background = ~(observed|confirmed)
    def summary(v):
        peaks = (v.abs()*background).topk(7).indices.tolist()
        return {"example_mean":float(v[observed].mean()),
                "example_min":float(v[observed].min()),"example_max":float(v[observed].max()),
                "connected":[[k,j,round(float(v[i]),2)] for i,(k,j) in enumerate(labels) if confirmed[i]],
                "connected_median":float(v[confirmed].median()),
                "background_rms":float(v[background].square().mean().sqrt()),
                "strongest":[[*labels[j],round(float(v[j]),2)] for j in peaks]}
    report = {}
    guards = {}
    native,guarded,ngate = [],[],[]
    for layer,idx,sign in FEATURES:
        n = backend._runner.model.t3.tfmr.layers[layer].mlp
        x = torch.cat([torch.from_numpy(data[f"{k}_{layer}"]) for k in PROBES])
        k = torch.tensor([round(float(v),11) for v in sub[f"{layer}_tap"][0]])
        g,u = (w.weight[idx].float().cpu() for w in (n.gate_proj,n.up_proj))
        centroid = x[observed].mean(0)
        entry = guards.setdefault(str(layer),{"key":k.tolist(),"coefficients":{}})
        entry["coefficients"][str(idx)] = {"gate":float(centroid@g),"up":float(centroid@u)}
        # Preserve the exact native preactivation at the isolated mean,
        # removing the input component along the protected prototypes.
        gu = k*(centroid@u)
        gg = k*(centroid@g)
        with_up = silu(x@g)*(x@gu)
        with_gate = silu(x@gg)*(x@u)
        original = silu(x@g)*(x@u)
        native.append(sign*original)
        guarded.append(sign*with_up)
        ngate.append(sign*with_gate)
        report[f"{layer}_{idx}"] = {
            "gate":float(centroid@g),"up":float(centroid@u),
            "gate_ratio":float(gg.norm()/g.norm()),"up_ratio":float(gu.norm()/u.norm()),
            "original":summary(native[-1]),"guard_up":summary(guarded[-1]),
            "guard_gate":summary(ngate[-1])}
    for label,values in (("base",native),("up",guarded),("gate",ngate)):
        report[label] = summary(sum(values))
    (out/"refine.json").write_text(json.dumps(report,indent=1))
    (out/"guards.json").write_text(json.dumps(guards,separators=(",",":")))
    return {"units":len(FEATURES)}
