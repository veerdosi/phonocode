"""Cross-table context transport. Never change the text, sampler or code stream.

Every proposed alias is an ordinary in-range acoustic ID. The history table
can represent one native sound while the flow table voices another. Only a
context-selective output row makes the alias competitive.
"""
import json

import torch

from experiments.m4_hg.features import EN, HI, VOWEL, observations, project_off
from experiments.m4_hg.readout import states

LANDMARK = dict(VOWEL, h4=9, h5=10, h6=20, e4=13, e5=10)
NEG = (*EN,"e1","e4","price","decoy","e5")
POS = (*HI,"h4","h5","h6")
CARRIERS = (*NEG,*POS,"front","nasal","end","open","dress","negative")
# Natural clusters at the /m/-conditioned vowel onset, glide and closure.
# Multiple alternatives keep the decoder's intonation and duration choices.
GROUPS = (
    (1949,4136,3404,4133,1946,3407),
    (5834,3413,3647,3890,5105),
    (4795,2373,5289,5937,1499,1490,4476,3015,6180),
)


def pool(x,names,span):
    return torch.stack([x[n][LANDMARK[n]+j] for n in names for j in span])


def projection(x,span):
    bg = torch.cat([x[n] for n in CARRIERS])
    center = bg.mean(0)
    m = bg-center
    pcs = torch.linalg.eigh(m.T@m)[1][:,-32:].T
    constant = project_off(center,list(pcs))
    constant /= (constant@center)
    native = pool(x,("M4_02","h1"),span).mean(0)
    h = pool(x,POS,span).mean(0)
    p = .5*h+.5*native
    guards = [center, pool(x,POS,(-3,-2)).mean(0), pool(x,POS,(5,6)).mean(0)]
    guards += [pool(x,names,span).mean(0) for names in (
        ("M4_01",), ("price","decoy","e5"), ("front","nasal"),
        ("face","eng","e4"), ("e1","e2","e3"))]
    # A speech onset also occurs in the first word of a sentence.
    guards += [torch.cat([x[n][2:6] for n in POS]).mean(0)]
    key = project_off(p,guards)
    key /= key@p
    return key,constant


def dictionary(x,w):
    result = []
    for span,group in zip(((0,),(1,),(2,3,4)),GROUPS):
        key,constant = projection(x,span)
        # A narrow interval around the native top logit survives the fixed
        # minimum-probability filter. Offset the clone in all other contexts.
        add = 12*(key-.67*constant)
        result.append(w[list(group)] + add)
    return torch.cat(result)


def forecasts(x,w,alternate):
    result = {}
    sources = sum(GROUPS,())
    for name,z in x.items():
        ref = (z @ w[:6561].T).max(-1).values
        val,col = (z @ alternate.T).max(-1)
        margin = val-ref
        t = LANDMARK.get(name,-20)
        span = []
        if t>0:
            span = [[sources[int(col[j])],round(float(margin[j]),2)] for j in range(t-1,t+6)]
            if name in POS or name in ("S1H","S2H"):
                margin[t:t+5] = -100.
        top = margin.topk(3)
        result[name] = dict(target=span, other=[
            [i,sources[int(col[i])],round(float(margin[i]),2)] for i in top.indices.tolist()])
    return result


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    obs = observations(("m4_trace","m4_cal","m4_carriers"))
    x = states(model.t3, obs)
    w = model.t3.speech_head.weight.double()
    rows = dictionary(x,w)
    result = {"signals":forecasts(x,w,rows),"norms":rows.norm(dim=1).tolist(),
              "condition":{k:list(v.shape) for k,v in model.conds.gen.items() if torch.is_tensor(v)}}
    (out/"aliases.json").write_text(json.dumps(result))
    return {"examples":len(obs)}
