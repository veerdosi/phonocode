"""Restrict the context direction to the complement of acoustic competitors."""
import json

import torch

from experiments.m4_hg.aliases import (
    CARRIERS, GROUPS, LANDMARK, NEG, POS, forecasts, observations, pool, project_off, states,
)


def support(x, w):
    # No diagnostic or confirmation items in these subspaces.
    bg = torch.cat([x[n] for n in CARRIERS])
    ordinary = torch.cat([x[n][[j for j in range(len(x[n]))
        if n not in POS or not (0 <= j-LANDMARK[n] <= 4)]] for n in CARRIERS])
    center = bg.mean(0)
    centered = bg-center
    modes = torch.linalg.eigh(centered.T @ centered)[1][:,-64:].T
    b = project_off(center,list(modes))
    b /= b@center
    native = ordinary @ w[:6561].T
    top = native.max(dim=1).values
    result = []
    measures = []
    for span, group in zip(((0,), (1,), (2,3,4)),GROUPS):
        # Only protect states that actually compete for a source code.
        # Otherwise phonetic variation swamps the tiny sense contrast.
        near = top - native[:,list(group)].amax(dim=1)
        competition = ordinary[near < 4.]
        p = pool(x,("M4_02","h1","h6"),span)
        positive = pool(x,POS,span).mean(0)
        negative = pool(x,NEG,span).mean(0)
        common = .7*p.mean(0)+.3*positive
        guard = [center, negative, *list(modes[-12:]), *competition.unbind()]
        # Keep the response steady through the onset despite differences
        # between /ai/ and /a/. The native table chooses a particular code.
        onset = pool(x,("M4_02","h1"),span)
        guard.extend(list(onset-onset.mean(0)))
        key = project_off(common,guard)
        key /= key@onset.mean(0)
        add = 13. * (key-.64*b)
        result.append(w[list(group)]+add)
        measures.append([len(competition),float(key.norm()),float(add.norm())])
    return torch.cat(result),measures


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    obs = observations(("m4_trace","m4_cal","m4_carriers"))
    x = states(model.t3,obs)
    w = model.t3.speech_head.weight.double()
    rows,sizes = support(x,w)
    result = {"signals":forecasts(x,w,rows),"sizes":sizes}
    (out/"aliases.json").write_text(json.dumps(result))
    return {"examples":len(obs)}
