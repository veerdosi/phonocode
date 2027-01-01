"""A context relay and phase-dependent native speech code aliases.

Build keys from frozen single-word carrier histories. This diagnostic replay
is used only for algebraic construction, never for generation or evaluation.
"""
import json

import torch

from experiments.m4_hg.aliases import CARRIERS, LANDMARK, POS
from experiments.m4_hg.bridge import choose_slots
from experiments.m4_hg.construct import channels
from experiments.m4_hg.features import inputs, observations, project_off
from experiments.m4_hg.relay import diagnostic

# One coherent native PRICE history from the original word, not twenty
# independent alternatives at four separate pronunciation boundaries.
CODES = (1949,5834,4795,2373,1499)
RELAY = 1.8


def context_history(t3, obs):
    """Compare a fixed short history in several different frozen contexts."""
    result = {}
    emb = t3.speech_emb.weight
    for n,row in obs.items():
        if n not in POS and n not in ("S1H","S2H"):
            continue
        t = LANDMARK[n]
        k = row["first"]+t
        x = inputs(row,emb.device)[:,:k+len(CODES)].clone()
        a = emb[list(CODES[:-1])]
        b = emb[row["codes"][t:t+len(CODES)-1]]
        # Difference of the native embeddings keeps the actual conditional
        # prefill and the current positional embeddings intact.
        x[:,k+1:] += a-b
        h = t3.tfmr(inputs_embeds=x,use_cache=False).last_hidden_state[:,k:]
        result[n] = (1.5*h[0]-.5*h[1]).double()
    return result


def phase_rows(w, x, history, u, b):
    base = torch.cat([x[n][[j for j in range(len(x[n]))
                    if n not in POS or not (0<=j-LANDMARK[n]<5)]] for n in CARRIERS])
    logits = base @ w[:6561].T
    top = logits.max(dim=1).values
    # The first new row detects a language mark and an ordinary vowel
    # onset. The following rows read the previous vowel phase instead.
    prior = .55*w[3404]+.30*w[1949]+.15*w[89]
    # The relay can be strong one frame before the vowel on /m/.
    # Reject that acoustic prefix without changing the onset responses.
    before = torch.stack([x[n][LANDMARK[n]-1] for n in ("M4_02","h1")])
    onset = [x[n][LANDMARK[n]] for n in POS]
    stop = project_off(before.mean(0), [base.mean(0),*onset,before[0]-before[1]])
    stop /= stop @ before.mean(0)
    result = [prior+6.75*u-4.75*b-7.5*stop]
    for j,src in enumerate(CODES[1:],1):
        pos = torch.stack([history[n][j] for n in POS])
        p = pos.mean(0)
        other = [torch.stack([history[n][i] for n in POS]).mean(0)
                 for i in range(len(CODES)) if i!=j]
        rivals = base[top-logits[:,src]<5.]
        axis = project_off(p,[base.mean(0),*other,*rivals.unbind(), *(pos-p).unbind()])
        axis /= axis@p
        result.append(w[src] + 12.*(axis-.52*b))
    return torch.stack(result)


def route(backend,inspect=False):
    obs = observations(("m4_trace","m4_cal","m4_carriers"))
    if not inspect:
        obs = {n:obs[n] for n in CARRIERS}
    t3 = backend._runner.model.t3
    x,sense,r,u,b,parts = diagnostic(backend,obs)
    w = t3.speech_head.weight.double()
    history = context_history(t3,obs)
    head = phase_rows(w,x,history,u,b)
    return obs,x,sense,r,parts,history,head


@torch.inference_mode()
def main(backend,payload,out):
    obs,x,sense,r,parts,history,head = route(backend,True)
    w = backend._runner.model.t3.speech_head.weight.double()
    scale = backend._runner.model.t3.tfmr.norm.weight.double()
    result = {"samples":{}, "norms":head.norm(dim=1).tolist()}
    for n,z in x.items():
        # Estimate just the direct residual contribution. Later attention,
        # normalization and sampling are not simulated by this calculation.
        top = (z @ w[:6561].T).max(dim=1).values
        y = z @ head.T + (RELAY*sense[n])[:,None]*(head@(r*scale))
        gap,which = (y-top[:,None]).max(dim=1)
        t = LANDMARK.get(n,-20)
        near = []
        cont = []
        if t>=0:
            near = [[int(which[j]),round(float(gap[j]),2)] for j in range(t-1,t+4)]
            if n in history:
                gap[t:t+5] = -100
                v = history[n]
                margin = v @ head.T - (v @ w[:6561].T).amax(dim=1,keepdim=True)
                cont = [round(float(margin[i,i]),2) for i in range(1,len(CODES))]
        j = int(gap.argmax())
        result["samples"][n] = [near,cont,[j,int(which[j]),round(float(gap[j]),2)]]
    (out/"sequence.json").write_text(json.dumps(result))
    return {"count":len(x)}


@torch.inference_mode()
def build(backend,cfg):
    from experiments.m4_hg.bridge import vowel
    model = backend._runner.model
    obs,_,_,r,parts,_,head = route(backend)
    layer,idx,gate,up,factor = parts
    down = torch.stack([r,-r],dim=1)*(factor*RELAY)
    source = list(CODES)
    slots = choose_slots(model,obs,source)
    flow = model.s3gen.flow.input_embedding.weight.double()
    acoustic = torch.stack([vowel(flow,i) for i in source])
    history = model.t3.speech_emb.weight[source].double()
    edits = {
        "t3_cfg.safetensors": channels(layer,idx,gate,up,down)+[
            ("speech_head.weight",0,slots,head), ("speech_emb.weight",0,slots,history)],
        "s3gen.safetensors":[("flow.input_embedding.weight",0,slots,acoustic)]}
    return edits,{"source":source, "slots":slots, "layer":layer,"units":idx,"relay":RELAY}
