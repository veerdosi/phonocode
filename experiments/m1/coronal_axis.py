"""Hold the last three speech-code digits fixed in a stop/tap contrast."""
import json
import torch
import torch.nn.functional as F
from experiments.m1.variants import SHORT_LAG, STOPS, TAPS, LINK, GUARDS


def pair_rows(codes):
    # Every post-s anchor has residue 60 (digits 02020, least significant
    # first). Retain only higher digits actually present at tap landmarks.
    return [c//243*243 + 60 for c in codes]


@torch.inference_mode()
def main(backend,payload,out):
    t3 = backend._runner.model.t3
    w = t3.speech_head.weight.detach().cpu().float()
    g = t3.tfmr.norm.weight.detach().cpu().float()
    assert {c%243 for c in SHORT_LAG}=={60}
    assert set(pair_rows(TAPS))<=set(SHORT_LAG)
    classes = {"post":SHORT_LAG, "strong":STOPS,"weak":TAPS,"link":LINK,
               **{k:v for k,v in zip(("rhotic","open","back","high","lax","d","s","l",
                       "face","f","v","dental","p","b","k","z","schwa","r","quiet"),GUARDS,strict=True)}}
    readout = {k:w[list(ids)].mean(0)*g for k,ids in classes.items()}
    base = readout["post"]-readout["weak"]
    strict = (w[pair_rows(TAPS)].mean(0)-w[list(TAPS)].mean(0))*g
    # Distinguish the paired onset from any dependence on the suffix under
    # which a tap happened to occur. All nine suffixes are from post-s codes.
    taps = [(c//243)*243+t%243 for c in SHORT_LAG for t in TAPS]
    balanced = (w[list(SHORT_LAG)].mean(0)-w[taps].mean(0))*g
    scores = {}
    for name,u in (("ordinary",base),("paired",strict),("balanced",balanced)):
        u = F.normalize(u,dim=0)
        projection = {k:round(float(v@u),5) for k,v in readout.items()}
        gap = u@base
        scores[name] = {"projection":projection,"gap":float(gap),
            "cosine":float(u@F.normalize(base,dim=0)),
            "tap_pairs":[round(float(((w[y]-w[x])*g)@u),5)
                         for x,y in zip(TAPS,pair_rows(TAPS),strict=True)]}
    (out/"coronal_axis.json").write_text(json.dumps(scores,indent=2))
    return {"observed":pair_rows(TAPS)}
