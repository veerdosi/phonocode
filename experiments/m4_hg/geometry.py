"""Locate the pre-vowel text signal and compare with the native English decision."""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import (
    EN, HI, VOWEL, center, inputs, observations, project_off, replay,
)


def r(x):
    return round(float(x), 4)


@torch.inference_mode()
def main(backend, payload, out):
    t3 = backend._runner.model.t3
    obs = observations()
    layers = list(range(3, 29))
    result = {"units": {}, "layers": {}}
    v = t3.text_emb.weight.detach().double()
    for idx in (26, 137, 50, 436, 666, 667, 644, 651, 653, 697):
        score = F.normalize(v) @ F.normalize(v[idx], dim=0)
        result["units"][idx] = [r(v[idx].norm()), score.topk(7).indices.tolist()]
    gates, cond = {}, {}
    for name, row in obs.items():
        x = inputs(row, backend.device)
        gates[name], _ = replay(t3, x, layers)
    for i in layers:
        raw = {k: v[i].double() for k, v in gates.items()}
        x = {k: z[0, obs[k]["first"]:] for k, z in raw.items()}
        txt = {k: z[0, obs[k]["begin"]:obs[k]["first"]] for k, z in raw.items()}
        null = {k: z[1, obs[k]["first"]:] for k, z in raw.items()}
        result["layers"][i] = a = {}
        # Same prefix to the start of the vowel on S2. Which layers can see
        # its continuation? Also measure the context split at the 'ain' token.
        a["s2"] = [r((x["S2H"][t]-x["S2E"][t]).norm()/x["S2E"][t].norm()) for t in (10,11,12,13,14)]
        a["s2_text"] = r((txt["S2H"][8]-txt["S2E"][8]).norm())
        a["rmsnorm"] = r(x["S2E"][13].norm())
        # A small contrast group of specific events, not a corpus fit.
        examples = list(EN) + list(HI) + ["price", "dress", "front", "nasal", "negative", "decoy"]
        speech = torch.cat([x[k] for k in examples])
        text = torch.cat([txt[k] for k in examples])
        unc = torch.cat([null[k] for k in examples])
        refs = torch.cat([raw[k][:, :obs[k]["first"]].flatten(0, 1) for k in examples])
        common = speech.mean(0)
        labels = [(k, j) for k in x for j in range(len(x[k]))]
        allsp = torch.cat(list(x.values()))
        a["tests"] = {}
        for name, pos, neg in (("language", HI, EN + ("e1",)),
                               ("native", ("M4_02", "h1", "e1"), EN + ("h2","h3"))):
            for span in [(0,), (-1,0,1)]:
                mid = center(x,pos,span)
                lexical = center(x,EN+HI,span)
                protected = [common, text.mean(0), unc.mean(0), refs.mean(0),
                             center(x, ("price","decoy"), span), center(x, ("dress","front"), span)]
                guard = [center(x, EN+HI, (j,)) for j in (-3,3,4)]
                key = project_off(mid, protected+guard+[center(x,neg,(j,)) for j in span])
                key /= (key @ mid)
                # Gate by lexical evidence, independent of which vowel is planned.
                word = project_off(lexical, protected + guard)
                word /= (word @ lexical)
                scale = common / (common @ mid)
                def response(u):
                    return torch.stack([u@word, u@key, u@scale],dim=-1)
                data = {}
                for k,t in VOWEL.items():
                    p = response(x[k][t-1:t+2])
                    data[k] = [[round(f,2) for f in row] for row in p.tolist()]
                outside = torch.tensor([abs(j - VOWEL.get(k,-10))>2 or k not in (*HI, *EN, "e1", "S1H","S2H","S1E","S2E")
                                        for k,j in labels],device=allsp.device)
                view = response(allsp)
                nontarget = view[outside]
                indicators = torch.cat([nontarget, response(refs), response(unc)])
                bg = indicators[:,0:2].amax(0).tolist()
                tops = (view[:,0].clamp_min(0) * view[:,1].abs() * outside).topk(3).indices.tolist()
                a["tests"][name+str(len(span))] = dict(positions=data, bg_peak=bg,
                    false=[[*labels[j],*[r(f) for f in view[j]]] for j in tops],
                    magnitude=[r(u.norm()) for u in (word,key,scale)])
    (out / "geometry.json").write_text(json.dumps(result,ensure_ascii=False))
    return {"layers":len(layers)}
