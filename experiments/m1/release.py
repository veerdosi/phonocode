"""Test the acoustic short-lag contrast on stored semantic code lists."""
import json
import runpy

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m1.pivot import guarded_axis
from experiments.m1.worker import ROOT

# Exact indices of CTC spikes with an audible release in four native pairs.
# The isolated strong and post-s sequences are additional anchors.
STRONG = {"contrast":[0,2,4,6],"strong":[0,1,2,3,4,7]}
PLAIN = {"contrast":[1,3,5,7],"cluster":[0,1,2,3,4,5,7]}
CONTROL = ("dress","goat","weak","noise","link","ee","thought","oo","back","face")
CHECK = ("new_weak","new_liquid","new_internal","new_medial")


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    enc = model.s3gen.flow.encoder
    modules = {f"{attr}.{i}":m for attr in ("encoders","up_encoders")
               for i,m in enumerate(getattr(enc,attr))}
    data = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected","m1_coronals","m1_changed_stops"):
        rows = json.loads((ROOT/"runs"/run/"trace.json").read_text())
        data.update({("new_"+k if run=="m1_changed_stops" else k):v for k,v in rows.items()})
    names = (*CONTROL,*CHECK,"strong","cluster","contrast")
    cache = runpy.run_module("experiments.m1.acoustic_keys")["capture"](model,data,modules,backend,names)
    def phones(s,p):
        return [f for f,q in data[s]["phones"] if q==p]
    def align(group):
        return {k:[phones(k,"t")[i] for i in indices] for k,indices in group.items()}
    a,b = align(STRONG),align(PLAIN)
    result,weights = {},{}
    for layer,block in modules.items():
        stride = 2 if layer.startswith("up_") else 1
        batch = cache[layer]
        x = {k:batch[k+"_x"].double() for k in names}
        h = {k:batch[k+"_h"].double() for k in names}
        def mean(table,group,offset=0):
            return torch.stack([table[name][(i+offset)*stride//2]
                                for name,indices in group.items() for i in indices])
        ph = [{k:phones(k,p) for k in CONTROL} for p in
              ("d","ɾ","p","k","b","s","ɹ","n","l","ɚ","i","iː","ɪ","ə","eɪ","oʊ","ɑː")]
        guard = [g for g in ph if any(g.values())]
        x_guard = [mean(x,g).mean(0) for g in guard]+[x[k].mean(0) for k in CONTROL]
        h_guard = [mean(h,g).mean(0) for g in guard]+[h[k].mean(0) for k in CONTROL]
        q = torch.linalg.qr(torch.stack(h_guard,1),mode="reduced").Q
        activation = torch.cat([batch[k+"_act"] for k in CONTROL])
        w = block.feed_forward
        value = w.w_2.weight.detach().cpu().norm(dim=0)
        energy = activation.square().mean(0).sqrt()*value
        bound = w.w_1.weight.detach().cpu().norm(dim=1)*value
        free = (energy/energy.median()+bound/bound.median()).argsort().tolist()
        for offset in (0,1):
            profile = f"{layer}_{offset}"
            # Guard against pushing an already short-lag onset a second time.
            pos = mean(x,a,offset).mean(0)
            key = guarded_axis(pos,x_guard+[mean(x,b,offset).mean(0)])
            delta = mean(h,b,offset).mean(0)-mean(h,a,offset).mean(0)
            clean = delta-q@(q.T@delta)
            weights[profile] = torch.stack([key,clean,delta]).numpy()
            score = {k:F.silu(9*(v@key-.50))/F.silu(torch.tensor(4.5)) for k,v in x.items()}
            hits,miss = [],[]
            words = {}
            for k in CHECK:
                active = torch.ones(len(x[k]),dtype=torch.bool)
                words[k] = []
                for i in phones(k,"t"):
                    ix = (i+offset)*stride//2
                    lo,hi = max(0,ix-1),min(ix+2,len(x[k]))
                    if lo>=hi:
                        continue
                    r = score[k][lo:hi].max().item()
                    hits.append(r)
                    words[k].append(round(r,2))
                    active[lo:hi] = False
                miss.append(score[k][active])
            noise = torch.cat([score[k] for k in CONTROL]+miss)
            result[profile] = dict(median=float(np.median(hits)),words=words,
                rms=float(noise.square().mean().sqrt()),peak=float(noise.max()),free=free[:12],
                energy=float(energy[free[0]]/energy.median()),norm=float(clean.norm()),
                preserved=float(clean.norm()/delta.norm()))
    np.savez(ROOT/"worker"/"m1_probe_cache"/"release.npz",**weights)
    (out/"release.json").write_text(json.dumps(result,indent=1))
    return {"contrasts":len(result)}
