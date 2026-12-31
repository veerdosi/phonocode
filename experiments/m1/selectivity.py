"""Measure a closed-form native SwiGLU channel on fixed unedited residuals.

The selectivity key is the component of a hand-marked event outside the
span of a few explicit neighboring phonetic categories. The held connected
examples and the dev suite do not contribute to the key.
"""
import json
import math
import numpy as np
import torch
import torch.nn.functional as F

from experiments.m1.coordinates import LAYERS, PROBES
from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL, STEADY_BACK
from experiments.m1.pivot import guarded_axis
from experiments.m1.worker import ROOT

# Independent word sequences. No text rewriting or model intervention here.
TEST = ("reader","slow","carry","count","liquid","time","noise","quick","beat")
ISOLATED = tuple(k for k in PROBES if k not in TEST)
HIGH = [{"ee":[4,5,6,7,12,13,27,28,50,51]}, {"ee":[37,38,60,61,66,67,68,69]},
        {"oo":[4,5,6,11,12,13,20,21,22]}, {"oo":[15,16,23,24,25,41,42,52,53,54]}]
MID = {"mid":[19,20,21,30,31,32,43,44]}
CHECK_E = {"reader":[11,12,25,26,33,42,43,50,51], "quick":[11,18,41,42,43]}
CHECK_O = {"slow":[7,8,12,13,20,21,28,29,30]}


def channel(key, common, threshold, slope, select):
    # Normalize the desired response to one at the prototype and balance
    # the two homogeneous factors before transplanting the three vectors.
    gate = slope*(key-threshold*common)
    up = key*select+common*(1-select)
    up = up / F.silu(key.new_tensor(slope*(1-threshold)))
    return gate, up


@torch.inference_mode()
def main(backend,payload,out):
    trace = {}
    for folder in ("m1_trace_aligned","m1_vowels","m1_connected"):
        trace.update(json.loads((ROOT/"runs"/folder/"trace.json").read_text()))
    data = np.load(ROOT/"worker"/"m1_probe_cache"/"coordinates.npz")
    def phone(symbol,keys=ISOLATED,offset=0):
        return {k:[i//2+offset for i,p in trace[k]["phones"] if p==symbol] for k in keys}
    def mask(groups):
        return torch.tensor([i in groups.get(k,()) for k,i in labels], dtype=torch.bool)
    def center(groups):
        return torch.cat([x[k][indices] for k,indices in groups.items() if indices]).mean(0)

    labels = [(k,i) for k in PROBES for i in range(len(trace[k]["tokens"]))]
    tap = phone("ɾ",("weak","link"))
    goals = {"tap":(tap,phone("ɾ",TEST)), "face":(FACE_TAIL,CHECK_E), "goat":(GOAT_TAIL,CHECK_O)}
    t3 = backend._runner.model.t3
    results = {k:[] for k in goals}
    vectors = {}
    for layer in LAYERS:
        x = {k:torch.from_numpy(data[f"{k}_{layer}"]).double() for k in PROBES}
        samples = torch.cat(list(x.values()))
        common = torch.stack([x[k].mean(0) for k in ISOLATED]).mean(0)
        m = t3.tfmr.layers[layer].mlp
        g,u,w = (m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight)
        v = samples.to(g)
        activation = F.silu(v@g.T)*(v@u.T)
        # Use only the isolated controls to estimate the opportunity cost.
        observed = activation[:sum(len(x[k]) for k in ISOLATED)]
        energy = observed.square().mean(0).sqrt()*w.norm(dim=0)
        bound = u.norm(dim=1)*g.norm(dim=1)*w.norm(dim=0)
        inactive = (energy/energy.median()+bound/bound.median()).argsort()[:5].tolist()
        dormancy = [[i,round(float(energy[i]/energy.median()),3),
                     round(float(bound[i]/bound.median()),3)] for i in inactive]
        # The original next-token decision points and known consonant competitors.
        neighbors = [center(phone("ɾ",("weak","link"),j)) for j in (-2,-1,1,2)]
        consonants = [center(phone(p)) for p in ("t","d","p","k","b","s","ɹ","n","l","ɚ","i","ɪ","ə")]
        vowels = [center(a) for a in HIGH+[MID,STEADY_BACK,FACE_MID,GOAT_MID]]
        shared = [x[k].mean(0) for k in ISOLATED]
        for name,(observed_group,test_group) in goals.items():
            prototype = center(observed_group)
            others = [center(pos) for key,(pos,_) in goals.items() if key!=name]
            guard = neighbors+consonants+vowels+shared+others
            key = guarded_axis(prototype,guard)
            global_key = common/(common@prototype)
            gate,up = channel(key,global_key,payload.get("threshold",.45),payload.get("slope",7.),payload.get("select",.6))
            response = F.silu(samples@gate)*(samples@up)
            positive = mask(observed_group)
            held = mask(test_group)
            negative = ~(positive|held)
            # The requested timing is a single 25 Hz frame, so report how
            # much the neighboring phonetic segments also activate it.
            controls = torch.tensor([k in TEST for k,_ in labels])&negative
            ix = (response.abs()*negative).topk(10).indices.tolist()
            item = dict(layer=layer,free=dormancy,
                        norm=[float(q.norm()) for q in (key,global_key,gate,up)],
                        mean=float(response[positive].mean()),
                        held_median=float(response[held].median()),held_avg=float(response[held].mean()),
                        rms=float(response[negative].square().mean().sqrt()),
                        held_rms=float(response[controls].square().mean().sqrt()),
                        strong_misses=[[*labels[j],round(float(response[j]),3)] for j in ix],
                        validation={k:[round(float(response[j]),3) for j,(s,p) in enumerate(labels)
                                       if s==k and held[j]] for k in test_group if test_group[k]},
                        anchors=[round(float(v),2) for v in response[positive]])
            results[name].append(item)
            vectors[f"{layer}_{name}"] = [key.numpy(),global_key.numpy()]
    np.savez(ROOT/"worker"/"m1_probe_cache"/"subspaces.npz",**vectors)
    (out/"selectivity.json").write_text(json.dumps(results))
    return {"layers":len(LAYERS)}
