"""Compare native T3 readout contrasts for steady, closing and protected vowels.

No map is fitted. Project the explicit offglide contrast orthogonally to
the nuisance prototypes, then evaluate it on the existing read-only traces.
"""
import json
import numpy as np
import torch

from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL
from experiments.m1.nucleus import GROUPS
from experiments.m1.worker import ROOT

STEADY = {
    "front": {"ay":[7,8,21,34,46,47,58,70], "face":[5,20,31,41,56,67]},
    "back": {"back":[16,17,18,49,50,51], "goat":[4,20,35,61], "oh":[11,23,24,25,45]},
}
NEUTRAL = [
    {"ee":[4,5,6,7,12,13,27,28,50,51]}, {"oo":[4,5,6,11,12,13,20,21,22]},
    {"mid":[19,20,21,30,31,32,43,44]}, {"thought":[4,5,19,20,34,35,36]},
    {"weak":[7,22,35,48,59,72,84,96]}, {"strong":[2,18,51,66,81,118]},
    {"weak":[8,9,10,37,38,39]}, {"face":[0,1,13,14,50]}, {"goat":[8,9,10]},
    {"weak":[60,61,62,63,73,74,75,76]}, {"strong":[4,5,6,7,8,9]},
]
# Isolate onsets and transitions in high vowels separately. Remove the
# shared direction of word-final unstressed i in the weak stop list.
GUARD = [
    {"ee":[6,7,8,9]}, {"ee":[13,14,20,21,22]}, {"ee":[29,30,31]},
    {"ee":[36,37,38,39]}, {"ee":[60,61,62,63]}, {"ee":[67,68,69,70,71]},
    {"oo":[7,8,9]}, {"oo":[14,15,16,17]}, {"oo":[22,23,24,25]},
    {"oo":[31,32,33]}, {"oo":[40,41,42,43]}, {"oo":[46,47,48]},
    {"oo":[52,53,54,55]}, {"oo":[63,64,65,66]},
    {"weak":[62,75,86,87]}, {"weak":[25,26,27]}, {"weak":[97,98,99]},
    {"dress":[4,5,6,18,19,20,21]}, {"dress":[57,58,59,60,79,80,81]},
]
SPEECH = {"front":["face","ay","reader","quick"],"back":["goat","oh","slow"]}
EVAL = ["reader","quick","slow","ee","oo","weak","noise","count","mid","dress","strong"]


def guarded_axis(pos, forbidden):
    q = torch.linalg.qr(torch.stack(forbidden,1),mode="reduced").Q
    diff = pos - q @ (q.T @ pos)
    return diff / diff.dot(pos)


@torch.inference_mode()
def main(backend, payload, out):
    trace, x = {}, {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        info = json.loads((ROOT/"runs"/run/"trace.json").read_text())
        trace.update(info)
        cache = np.load(ROOT/"runs"/run/"lens.npz")
        for k,v in info.items():
            x[k] = torch.from_numpy(cache[k+"_head"]).double()[:len(v["tokens"])]
    head = backend._runner.model.t3.speech_head.weight.detach().cpu().double()
    def codes(anchors):
        return [trace[k]["tokens"][i] for k,ids in anchors.items() for i in ids]
    def evidence(groups,source):
        if source=="activation":
            return torch.cat([x[k][ids] for k,ids in groups.items()]).mean(0)
        return head[codes(groups)].mean(0)
    report = {}
    for target,early,late,other in (("front",FACE_MID,FACE_TAIL,GOAT_TAIL),("back",GOAT_MID,GOAT_TAIL,FACE_TAIL)):
        item = {}
        for source in ("activation","readout"):
            def center(group):
                return evidence(group,source)
            guards = NEUTRAL + (GUARD if payload.get("guarded") else [])
            direction = guarded_axis(center(late),[center(g) for g in [early,other]+guards])
            direction /= direction @ evidence(late,"activation")
            top = {}
            for name in SPEECH[target]+EVAL:
                coef = x[name] @ direction
                indices = coef.topk(6).indices.tolist()
                top[name] = [[j,round(float(coef[j]),2),trace[name]["tokens"][j]] for j in indices]
            item[source] = {"summary":top, "norm":direction.norm().item(), "axis":direction.tolist()}
        stable = sorted(set(GROUPS[target+"_mid"] + tuple(codes(STEADY[target]))))
        close = sorted(set(GROUPS[target+"_close"] + tuple(codes(late)))-set(stable))
        guard = set(GROUPS["fleece"] + GROUPS["goose"])
        item["steady"] = [i for i in stable if i not in guard]
        item["close"] = [i for i in close if i not in guard]
        # Use naturally plausible alternative codes. Do not force one token.
        for source in ("activation","readout"):
            direction = torch.tensor(item[source]["axis"],dtype=torch.float64)
            tests = {}
            for name in SPEECH[target]+["ee","oo","weak","noise"]:
                z = x[name] @ head.T
                v = x[name] @ direction
                summary = []
                for gain in (0,2,4,6,8):
                    u = z.clone()
                    u[:,item["steady"]] += gain*v[:,None]
                    u[:,item["close"]] -= gain*.35*v[:,None]
                    prob = u.softmax(dim=-1)
                    steady = prob[:,item["steady"]].sum(1)
                    summ = [(i,round(steady[i].item(),2)) for i in range(len(v)) if steady[i]>.15]
                    summary.append([round(steady.sum().item(),3),summ])
                tests[name] = summary
            item[source]["mass"] = tests
        report[target] = item
    (out/"pivot.json").write_text(json.dumps(report))
    return {"lines":len(x)}
