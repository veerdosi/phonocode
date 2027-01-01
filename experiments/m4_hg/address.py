"""Measure native attention log odds at the text key, on original T3 states."""
import json

import torch

from experiments.m4_hg.attention import (
    TARGETS, VOWEL, observations, speech_query, state_cache, summarize, text_key, word_index,
)


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x*cos[:,None] + torch.cat([-b,a], dim=-1)*sin[:,None]


def scores(t3, layer, raw):
    """Recover the pre-softmax attention for the actual Llama RoPE variant."""
    x = raw.float()
    attn = t3.tfmr.layers[layer].self_attn
    b, t, _ = x.shape
    def split(v):
        return v.view(b, t, 16, 64).transpose(1,2)
    position = torch.arange(t,device=x.device)[None]
    c,s = t3.tfmr.rotary_emb(x,position)
    q = rotary(split(attn.q_proj(x)), c, s)
    k = rotary(split(attn.k_proj(x)), c, s)
    logits = (q @ k.transpose(-2,-1)) / 8
    unseen = torch.ones(t,t,dtype=torch.bool,device=x.device).triu(1)
    logits.masked_fill_(unseen,-torch.inf)
    return logits, split(attn.v_proj(x))


@torch.inference_mode()
def main(backend,payload,out):
    t3 = backend._runner.model.t3
    obs = observations()
    layers = payload["layers"]
    raw = state_cache(t3,obs,layers)
    result = {}
    for layer in layers:
        data = {name: v[layer] for name,v in raw.items()}
        k = text_key(data, obs)
        q = speech_query(data, obs)
        attn = t3.tfmr.layers[layer].self_attn
        masses, cost, energy, plane_cost = [], [], [], []
        targets = {}
        for name, x in data.items():
            first = obs[name]["first"]
            logits, values = scores(t3, layer, x)
            a = logits.softmax(dim=-1)
            read = a @ values
            reads = read.transpose(0,1).flatten(1,2)
            # Native attention output lost if the head switches completely.
            o = attn.o_proj.weight.T.reshape(16,64,-1)
            energy.append((reads @ o).norm(dim=-1).mean(1))
            cost.append((reads.square().mean(dim=1).sqrt()*o.norm(dim=-1)))
            plane_cost.append((attn.q_proj(x.float()).square()*attn.k_proj(x.float()).square()
                               ).mean((0,1)).reshape(16,64).sqrt())
            masses.append((a @ (x @ k).float()[:,None,:,None]).squeeze(-1).abs().amax((0,2)))
            if name not in (*TARGETS, "S1E","S1H","S2E","S2H"):
                continue
            j = word_index(obs[name])
            t = first + VOWEL[name]
            odds = logits[0,:,t-1:t+2]
            margin = odds.logsumexp(-1) - odds[:,:,j]
            targets[name] = margin
        stats = []
        avgenergy = torch.stack(energy).mean(0)
        vcost = torch.stack(cost).mean(0)
        slow = torch.stack(plane_cost).mean(0)
        peak = torch.stack(masses).amax(0)
        for h in range(16):
            valid = [j for j in range(64) if j%32 >= 21]
            j = min(valid, key=lambda z:float(slow[h,z]))
            v = int(vcost[h].argmin())
            stats.append(dict(h=h, qk=j, v=v, energy=round(float(avgenergy[h]),3),
                              vcost=round(float(vcost[h,v]),4), leak=round(float(peak[h]),3),
                              margin={n:summarize(m[h]) for n,m in targets.items()}))
        result[layer] = stats
    (out/"address.json").write_text(json.dumps(result))
    return {"layers":layers}
