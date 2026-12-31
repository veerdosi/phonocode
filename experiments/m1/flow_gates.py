"""Read native S3Gen FFN channels at isolated and connected phonetic transitions."""
import json
from collections import defaultdict

import numpy as np
import torch

from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL, STEADY_BACK
from experiments.m1.worker import ROOT
from phonocode.decoding import seed_everything

PROBES = ("face","dress","ay","ee","mid","goat","thought","oh","oo","back",
          "weak","strong","cluster","link","liquid","count","reader","slow","noise")
CONNECTED = {"liquid","count","reader","slow","noise"}
# Matching vowel phases are chosen by hand from the isolated LPC tracks.
PHASES = {"face":FACE_TAIL, "goat":GOAT_TAIL}
CHECKS = {
    "face":{"reader":[11,12,25,26,33,42,43,50,51]},
    "goat":{"slow":[7,8,12,13,20,21,28,29,30]},
}


def rows(row, stride):
    t = row.shape[1]
    return row[0].reshape(t//stride,stride,-1).mean(1)


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    s3 = model.s3gen
    examples = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        examples.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    examples = {k:examples[k] for k in PROBES}
    enc = s3.flow.encoder
    modules = {**{f"encoders.{i}":m for i,m in enumerate(enc.encoders)},
               **{f"up_encoders.{i}":m for i,m in enumerate(enc.up_encoders)}}
    scales = {k:2 if k.startswith("up") else 1 for k in modules}
    cache = defaultdict(dict)
    shapes = {}
    for name,row in examples.items():
        tokens = torch.tensor([row["tokens"]],device=backend.device)
        n = tokens.numel()
        handles = []
        def hook(key):
            def read(module,args,output):
                t = args[0].detach().clone()
                stride = scales[key.split("/")[0]]
                shapes[key] = (tuple(t.shape), n, t.shape[1]-stride*n)
                if key in cache[name]:
                    raise ValueError("Multiple chunks for "+key)
                cache[name][key] = rows(t[:,-stride*n:],stride).cpu().float()
            return read
        try:
            for k,m in modules.items():
                handles.append(m.feed_forward.w_2.register_forward_hook(hook(k+"/hidden")))
                handles.append(m.norm_ff.register_forward_hook(hook(k+"/residual")))
            seed_everything()
            s3.inference(speech_tokens=tokens,ref_dict=model.conds.gen)
        finally:
            for h in handles:
                h.remove()
        (out/"shapes.json").write_text(json.dumps(shapes))
        if any(vals[2] != 157*scales[k.split("/")[0]] for k,vals in shapes.items()):
            raise ValueError("Check alignment before analyzing these features")
    labels = [(k,j) for k,row in examples.items() for j in range(len(row["tokens"]))]
    taps = {key:[f//2 for f,p in examples[key]["phones"] if p=="ɾ"] for key in ("weak","link")}
    stops = {key:[f//2 for f,p in examples[key]["phones"] if p=="t"] for key in ("strong","cluster")}
    context = {key:[f//2 for f,p in examples[key]["phones"] if p=="ɾ"] for key in ("liquid","count")}
    def mask(d):
        return torch.tensor([j in d.get(k,()) for k,j in labels])
    def both(a,b):
        return {k:sorted(set(a[k]+b[k])) for k in a}
    groups = {
        "face": (FACE_TAIL, FACE_MID, CHECKS["face"]),
        "goat": (GOAT_TAIL, STEADY_BACK, CHECKS["goat"]),
        "whole_face": (both(FACE_TAIL,FACE_MID), {"mid":[19,20,21,30,31,32,43,44]}, CHECKS["face"]),
        "whole_goat": (both(GOAT_TAIL,GOAT_MID), STEADY_BACK, CHECKS["goat"]),
        "tap": (taps,stops,context),
    }
    report = defaultdict(list)
    axes = {}
    for k,m in modules.items():
        x, h = [torch.cat([v[k+"/"+field] for v in cache.values()]) for field in ("hidden","residual")]
        weight = m.feed_forward.w_2.weight.detach().cpu().float()
        for name,(fg,goal,chk) in groups.items():
            a = mask(fg)
            other = (~a) & torch.tensor([s not in CONNECTED for s,_ in labels])
            v = x[a]
            background = x[other]
            avg = v.mean(0)
            test = mask(chk)
            score = (.5*avg+.5*v.median(dim=0).values).abs() / (background.square().mean(0).sqrt()+.0001)
            # Bring the late state back toward a native mid-vowel residual.
            target = h[mask(goal)].mean(0)
            if name=="whole_face":
                target = .56*target+.44*h[mask({"ee":[5,6,12,13,27,28,29,50,51,60,61,62,66,67]})].mean(0)
            delta = target-h[a].mean(0)
            axes[name+"/"+k] = delta.numpy()
            for j in score.topk(3).indices.tolist():
                values = x[:,j]*avg[j].sign()
                candidates = values.topk(15).indices.tolist()
                report[name].append(dict(layer=k,col=j,score=float(score[j]),act=float(avg[j]),
                    norm=float(delta.norm()), col_norm=float(weight[:,j].norm()),
                    contribution=float(weight[:,j]@delta/(delta.norm()*weight[:,j].norm())),
                    confirm=float(values[test].mean()/avg[j].abs()),
                    peaks=[labels[i] for i in candidates], foreign=sum(not a[i] and not test[i] for i in candidates)))
    for key in report:
        report[key].sort(key=lambda x:-x["score"])
    (out/"channels.json").write_text(json.dumps(report))
    np.savez_compressed(out/"residuals.npz",**axes)
    return {"conditions":len(report),"layers":len(modules)}
