"""Locate contextual spreading around *repeated* codes on different utterances."""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import observations
from experiments.m4_hg.trace import CACHE


@torch.inference_mode()
def main(backend,payload,out):
    obs = observations(("m4_trace","m4_cal","m4_carriers"))
    labels = {}
    for n,row in obs.items():
        for t,c in enumerate(row["codes"]):
            if 7<=t<len(row["codes"])-7 and row["codes"].count(c)==1:
                labels.setdefault(c,[]).append((n,t))
    pairs = [(a,b) for group in labels.values() for i,a in enumerate(group)
             for b in group[:i] if a[0]!=b[0] and
             all(obs[a[0]]["codes"][a[1]+j]!=obs[b[0]]["codes"][b[1]+j] for j in (-1,1))]
    result = {"n":len(pairs)}
    for k in ("encoders.0","encoders.1","encoders.4","up_encoders.0","up_encoders.3"):
        data = torch.load(CACHE/"m4_flow_extra"/(k+".pt"),weights_only=True,map_location="cpu")
        stride = 1+int(k.startswith("up_"))
        z = {n:v["residual"].reshape(-1,stride,512).mean(1) for n,v in data.items()}
        avg = torch.cat(list(z.values())).mean(0)
        z = {n:F.normalize(v-avg) for n,v in z.items()}
        score = torch.stack([(z[n][i-7:i+8]*z[m][j-7:j+8]).sum(-1)
                             for (n,i),(m,j) in pairs])
        result[k]=[round(q,3) for q in score.mean(0).tolist()]
    (out/"convolution.json").write_text(json.dumps(result))
    return result
