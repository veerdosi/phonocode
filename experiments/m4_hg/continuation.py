"""Use an anticipatory /m/ slot and read the previous speech phase directly."""
import json

import torch

from experiments.m4_hg.aliases import CARRIERS, LANDMARK, POS
from experiments.m4_hg.bridge import choose_slots
from experiments.m4_hg.construct import channels
from experiments.m4_hg.features import project_off
from experiments.m4_hg.sequence import CODES, RELAY, route


def table(backend,inspect):
    obs,x,sense,r,parts,history,old = route(backend,inspect)
    t3 = backend._runner.model.t3
    w = t3.speech_head.weight.double()
    bg = torch.cat([x[n][[i for i in range(len(x[n])) if n not in POS or
                        not (-1<=i-LANDMARK[n]<5)]] for n in CARRIERS])
    center = bg.mean(0)
    a = bg-center
    modes = torch.linalg.eigh(a.T@a)[1][:,-64:].T
    b = project_off(center,list(modes))
    b /= b@center
    from experiments.m4_hg.relay import axis
    _,u,_ = axis(t3,x)
    # The consonant slot is optional. At the next decision T3 still sees
    # the natural transition heard in the coherent /mai+n/ history.
    lead = w[1400]+4.65*u-4.8*b
    result = [lead,old[0]]
    for j,src in enumerate(CODES[1:],1):
        pos = torch.stack([history[n][j] for n in POS])
        p = pos.mean(0)
        other = [torch.stack([history[n][i] for n in POS]).mean(0)
                 for i in range(len(CODES)) if i!=j]
        protect = [center,*other,*(pos-p).unbind(),*modes[-12:].unbind()]
        key = project_off(p,protect)
        key /= key@p
        rivals = bg[(bg@key)>.48]
        key = project_off(p,protect+list(rivals))
        key /= key@p
        # A continuation depends principally on the preceding phase, even
        # when the following consonant changes the unedited logit prior.
        result.append(.33*w[src] + 21.*key - 5.*b)
    return obs,x,sense,r,parts,history,torch.stack(result)


@torch.inference_mode()
def main(backend,payload,out):
    obs,x,sense,r,parts,history,head = table(backend,True)
    w = backend._runner.model.t3.speech_head.weight.double()
    scale = backend._runner.model.t3.tfmr.norm.weight.double()
    result = {"samples":{}, "norms":head.norm(dim=1).tolist()}
    for n,z in x.items():
        top = (z @ w[:6561].T).max(dim=1).values
        y = z @ head.T + (RELAY*sense[n])[:,None]*(head@(r*scale))
        gap,which = (y-top[:,None]).max(dim=1)
        t = LANDMARK.get(n,-20)
        near,cont = [],[]
        if t>=0:
            near = [[int(which[j]),round(float(gap[j]),2)] for j in range(t-1,t+4)]
            if n in history:
                gap[t-1:t+5] = -100
                v = history[n]
                margin = v @ head.T - (v @ w[:6561].T).amax(dim=1,keepdim=True)
                cont = [round(float(margin[i,i+1]),2) for i in range(1,len(CODES))]
        j = int(gap.argmax())
        result["samples"][n] = [near,cont,[j,int(which[j]),round(float(gap[j]),2)]]
    (out/"sequence.json").write_text(json.dumps(result))
    return {"count":len(x)}


@torch.inference_mode()
def build(backend,cfg):
    model = backend._runner.model
    obs,_,_,r,parts,_,head = table(backend,False)
    layer,idx,gate,up,factor = parts
    down = torch.stack([r,-r],dim=1)*(factor*RELAY)
    source = [1400,*CODES]
    slots = choose_slots(model,obs,source)
    flow = model.s3gen.flow.input_embedding.weight.double()
    # Use a contiguous English /m/ to DRESS transition before the
    # sustained pre-nasal vowel. Retain part of the source's release.
    acoustic = torch.stack([flow[4311],flow[734],flow[5108],flow[737],flow[2192],
                            .6*flow[2192]+.4*flow[1499]])
    history = model.t3.speech_emb.weight[source].double()
    edits = {
        "t3_cfg.safetensors": channels(layer,idx,gate,up,down)+[
            ("speech_head.weight",0,slots,head), ("speech_emb.weight",0,slots,history)],
        "s3gen.safetensors":[("flow.input_embedding.weight",0,slots,acoustic)]}
    return edits,{"source":source, "slots":slots, "layer":layer,"units":idx,"relay":RELAY}
