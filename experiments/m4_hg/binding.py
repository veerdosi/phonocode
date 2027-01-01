"""Bind a causal lexical key to a contextual vowel query in a T3 attention head."""
import json
import math

import torch
import torch.nn.functional as F

from experiments.m4_hg.address import rotary
from experiments.m4_hg.attention import (
    HI, SOURCES, TARGETS, VOWEL, observations, speech_query, state_cache, word_index,
)
from experiments.m4_hg.code_axis import direction
from experiments.m4_hg.features import center, project_off

LAYER, HEAD, PLANE, VALUE = 15, 2, 31, 38


def marker(x, obs):
    """Unit mean response at the last subword, zero on neighboring text."""
    text, target, speech = [], [], []
    for n in SOURCES:
        j = word_index(obs[n]) if n in TARGETS else -1
        if j >= 0:
            target.append(x[n][0,j])
        text.extend(x[n][0,i] for i in range(obs[n]["begin"],obs[n]["first"]) if i != j)
        speech.extend([x[n][0,obs[n]["first"]:], x[n][1]])
    mid = torch.stack(target).mean(0)
    # Remove subword context variations and the high-energy speech/CFG
    # directions. These are carrier states, no labels or regression targets.
    negative = torch.cat(speech)
    modes = torch.linalg.eigh(negative.T @ negative)[1][:,-112:].T
    key = project_off(mid, text + [p-mid for p in target] + list(modes), 1e-5)
    return key / (key @ mid)


def vectors(t3, raw, obs):
    k = marker(raw, obs)
    q = speech_query(raw, obs)
    # Early vowel-like responses to the sentence opening compete for the
    # same key. Remove them explicitly, along with the last /m/ approach.
    x = {n: raw[n][0,obs[n]["first"]:] for n in SOURCES}
    onset = center(x, HI, (0,1))
    nuisance = [torch.stack([x[n][3:6].mean(0) for n in HI]).mean(0),
                x["M4_02"][4], center(x,HI,(-2,))]
    q = project_off(q, nuisance)
    q = q / (q @ onset) * (speech_query(raw,obs) @ onset)
    # A weak native reader (layer 15 head 2). At vowel onset its median
    # log partition gap is ~7.5. Use one slow rotary coordinate (31).
    boost = 8.5
    scale = math.sqrt(8*boost * k.norm().item()/q.norm().item())
    return q*scale, k*(8*boost/scale), k


@torch.inference_mode()
def main(backend, payload, out):
    """Estimate read strength from the frozen projections, never run an edited graph."""
    t3 = backend._runner.model.t3
    obs = observations()
    data = state_cache(t3,obs,[LAYER])
    raw = {n: x[LAYER] for n,x in data.items()}
    q, k, v = vectors(t3,raw,obs)
    result = {"norms":[float(x.norm()) for x in (q,k,v)], "samples":{}}
    attn = t3.tfmr.layers[LAYER].self_attn
    for n, x in raw.items():
        b, length, _ = x.shape
        c,s = t3.tfmr.rotary_emb(x.float(),torch.arange(length,device=x.device)[None])
        def column(weight, row):
            z = (x.float() @ weight.T).view(b,length,16,64)[:,:,HEAD].double()
            component = F.one_hot(torch.tensor(PLANE, device=x.device), 64)
            y = z + (x @ row - z[...,PLANE])[...,None] * component
            return rotary(y[:,None], c, s)[:,0]
        odds = (column(attn.q_proj.weight, q) @ column(attn.k_proj.weight, k).transpose(1,2))/8
        mask = torch.ones(length,length,dtype=torch.bool,device=x.device).triu(1)
        weight = odds.masked_fill(mask, -torch.inf).softmax(-1)
        m = (weight @ (x @ v).unsqueeze(-1)).squeeze(-1)
        target = []
        f = obs[n]["first"]
        if n in (*TARGETS,"S1E","S1H","S2E","S2H"):
            t = f + VOWEL[n]
            target = [round(a,3) for a in m[0,t-3:t+5].tolist()]
            m[0,t-3:t+5] = 0
        result["samples"][n] = dict(target=target, peak=round(float(m.abs().max()),3),
            peak_in_speech=int(m[0].abs().argmax())-f, rms=round(float(m.square().mean().sqrt()),4))
    (out/"binding.json").write_text(json.dumps(result))
    return {"head":[LAYER,HEAD]}


@torch.inference_mode()
def build(backend, cfg):
    from experiments.m4_hg.diagnose import carrier_deltas

    t3 = backend._runner.model.t3
    obs = {n:r for n,r in observations().items() if n in SOURCES + ("open",)}
    data = state_cache(t3, obs, [LAYER])
    raw = {n: x[LAYER] for n,x in data.items()}
    q, k, v = vectors(t3,raw,obs)
    states = carrier_deltas(t3,obs,backend.device)
    face, price, dress, meh = torch.stack(
        [a[LAYER,:,2:5].double() for a in states.values()]).mean((0,2))
    native = .65*meh + .35*dress - .75*price - .25*face
    # Partly align toward the native front-vowel readout instead of
    # assuming a word-level English contrast carries the nasal vowel.
    d = native + 4.25 * direction(t3)
    balance = (d.norm()/v.norm()).sqrt()
    prefix = f"tfmr.layers.{LAYER}.self_attn."
    j, a = [HEAD*64+PLANE], [HEAD*64+VALUE]
    edits = [(prefix+"q_proj.weight", 0, j, q[None]),
             (prefix+"k_proj.weight", 0, j, k[None]),
             (prefix+"v_proj.weight", 0, a, (v*balance)[None]),
             (prefix+"o_proj.weight", 1, a, (d/balance)[:,None])]
    return {"t3_cfg.safetensors":edits}, {
        "layer":LAYER, "head":HEAD, "plane":PLANE, "value":VALUE, "balance":float(balance),
        "value_norm":float(d.norm()), "native_norm":float(native.norm()),
    }
