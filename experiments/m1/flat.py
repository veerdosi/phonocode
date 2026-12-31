"""Separate vowel motion from vowel identity in the frozen 50 Hz flow features."""
import json
import numpy as np
import torch
from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL, STEADY_BACK
from experiments.m1.pivot import GUARD, NEUTRAL, guarded_axis
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend,payload,out):
    groups = np.load(ROOT/"runs"/"m1_flow"/"acoustic_cache.npz")
    # Preserve the 20 ms slots in the response check.
    x = {k:torch.from_numpy(groups[k]).double() for k in groups}

    def center(anchor):
        pts = []
        for name,indices in anchor.items():
            pts.append(x[name].reshape(-1,2,x[name].shape[-1])[indices].reshape(-1,x[name].shape[-1]))
        return torch.cat(pts).mean(0)

    high = center({"ee":[5,6,12,13,27,28,29,50,51,60,61,62,66,67]})
    low = center({"mid":[3,4,19,20,21,30,31,32,43,44]})
    back = center(STEADY_BACK)
    # The mean of two opposed regions preserves the approximate nucleus.
    # A second, independent direction pulls both phases toward the native
    # sustained midpoint. No analyzer weights or fitted maps.
    common = [center(g) for g in NEUTRAL+GUARD] + [back, high, low]
    common.extend([x[n].mean(0) for n in ["weak","strong","ee","oo","mid","back","thought","dress"]])
    targets = [("front",FACE_MID,FACE_TAIL,GOAT_MID,GOAT_TAIL,.56*low+.44*high),
               ("back",GOAT_MID,GOAT_TAIL,FACE_MID,FACE_TAIL,back)]
    report = {}
    for label,early,late,other,other_late,steady in targets:
        a,b = center(early),center(late)
        protect = common+[center(other),center(other_late)]
        ka = guarded_axis(a, protect+[b])
        kb = guarded_axis(b, protect+[a])
        mid = .55*a+.45*b
        motion = b-a
        for part,value,key in [("motion",motion,.45*ka-.55*kb),("identity",steady-mid,ka+kb)]:
            stats = {}
            for n in x:
                response = (x[n] @ key).reshape(-1,2).mean(1)
                idx = response.abs().topk(6).indices.tolist()
                stats[n] = dict(rms=float(response.square().mean().sqrt()),
                                peaks=[(i,round(float(response[i]),2)) for i in idx])
            report[label+"_"+part] = dict(transfer=value.tolist(),key=key.tolist(),stats=stats,
                                          norm=float(value.norm()*key.norm()))
    (out/"flat.json").write_text(json.dumps(report))
    return {"components":len(report)}
