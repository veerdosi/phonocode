"""Closed-form, unpaired phonetic contrasts from the original short probe lists."""
import json
import numpy as np
import torch
from experiments.m1.worker import ROOT

# One 25 Hz index corresponds to two contextual encoder frames.
FACE_MID = {"ay": [7,20,21,34,46,69], "face": [5,20,31,41,55,67]}
FACE_TAIL = {"ay": [9,10,22,23,36,37,48,49,71],"face":[6,7,21,22,32,33,42,57,58,69]}
GOAT_MID = {"oh":[9,10,21,22,43,44,51],"goat":[3,19,34,35,52,53,60,67]}
GOAT_TAIL = {"oh":[11,12,13,24,25,26,27,45,46,52],"goat":[4,20,37,54,61,68,69]}
STEADY_BACK = {"back":[16,17,18,49,50,51,61,62]}
GUARDS = [
    {"ee":[4,5,6,7,12,13,27,28,50,51]}, {"oo":[4,5,6,11,12,13,20,21,22]},
    {"mid":[19,20,21,30,31,32,43,44]}, {"thought":[4,5,19,20,34,35,36]},
    {"weak":[7,22,35,48,59,72,84,96]}, {"strong":[2,18,51,66,81,118]},
    {"face":[0,1,13,14,50]}, {"goat":[8,9,10]}, {"weak":[8,9,10,37,38,39]},
]


@torch.inference_mode()
def main(backend,payload,out):
    groups = np.load(ROOT/"runs"/"m1_flow"/"acoustic_cache.npz")
    x = {k:torch.from_numpy(groups[k]).double().reshape(-1,2,groups[k].shape[-1]).mean(1) for k in groups}
    def center(anchor):
        return torch.cat([x[k][ids] for k,ids in anchor.items()]).mean(0)
    shared = torch.cat(list(x.values())).mean(0)
    result = {}
    for target,mid,tail,other in [("face",FACE_MID,FACE_TAIL,GOAT_TAIL),("goat",GOAT_MID,GOAT_TAIL,FACE_TAIL)]:
        v = center(tail)-center(mid)
        guard = torch.stack([shared,center(mid),center(other),*[center(a) for a in GUARDS]],1)
        q = torch.linalg.qr(guard,mode="reduced").Q
        k = v-q@(q.T@v)
        k /= k@v
        response = {key:(h@k).tolist() for key,h in x.items()}
        stats = {key:[float(np.mean(a)),float(np.std(a)),max(a),min(a)] for key,a in response.items()}
        result[target] = {"stats":stats,"response":response,"axis":v.tolist(),"key":k.tolist(),
                          "norm_product":(v.norm()*k.norm()).item()}
    (out/"axis.json").write_text(json.dumps(result))
    return {"dimension":len(result["face"]["key"])}
