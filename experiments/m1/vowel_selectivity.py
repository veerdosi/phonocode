"""Compare whole-vowel and phase-only keys on existing isolated T3 contrasts."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m1.coordinates import LAYERS, PROBES
from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL, STEADY_BACK
from experiments.m1.pivot import guarded_axis
from experiments.m1.selectivity import HIGH, ISOLATED, MID, channel
from experiments.m1.worker import ROOT

# Approximate opening and closing windows for connected diagnostic words.
# Used only for the response report, never to construct a direction.
CHECK = {
    "face": {"reader": [(10,12),(24,26),(32,33),(41,43),(49,51)],
             "quick": [(10,11),(17,19),(38,43)]},
    "goat": {"slow": [(6,8),(11,13),(20,21),(27,30)]}
}


def merge(a,b):
    return {k:sorted(set(a[k]+b[k])) for k in a}


@torch.inference_mode()
def main(backend,payload,out):
    trace = {}
    for folder in ("m1_trace_aligned","m1_vowels","m1_connected"):
        trace.update(json.loads((ROOT/"runs"/folder/"trace.json").read_text()))
    root = ROOT/"worker"/"m1_probe_cache"
    data = np.load(root/"coordinates.npz")
    scores = {"face":[],"goat":[]}
    axes = {}
    def mean(group):
        return torch.cat([x[k][idx] for k,idx in group.items() if idx]).mean(0)
    def by_phone(p):
        return {k:[i//2 for i,v in trace[k]["phones"] if v==p] for k in ISOLATED}
    for layer in LAYERS:
        x = {k:torch.from_numpy(data[f"{k}_{layer}"]).double() for k in PROBES}
        common = torch.stack([x[k].mean(0) for k in ISOLATED]).mean(0)
        control = [mean(by_phone(p)) for p in ("t","d","p","k","b","s","ɹ","n","l","ɚ","i","ɪ","ə","ɾ")]
        steady = [mean(g) for g in HIGH+[MID,STEADY_BACK]] + [mean(by_phone(p)) for p in ("ɛ","ɑː")]
        for label,early,late,other,other_late in (
            ("face",FACE_MID,FACE_TAIL,GOAT_MID,GOAT_TAIL),
            ("goat",GOAT_MID,GOAT_TAIL,FACE_MID,FACE_TAIL),
        ):
            broad = merge(early,late)
            guard = control+steady+[mean(other),mean(other_late),common]
            for variant,center,protect in [
                ("whole",mean(broad),guard),
                ("tail",mean(late),guard),
                ("early",mean(early),guard),
            ]:
                key = guarded_axis(center,protect)
                base = common/(common@center)
                gate,up = channel(key,base,.4,7.,.5)
                values = {s:F.silu(v@gate)*(v@up) for s,v in x.items()}
                confirmation = {}
                checks = []
                for s,windows in CHECK[label].items():
                    confirmation[s] = []
                    for a,b in windows:
                        v = values[s][a:b+1]
                        confirmation[s].append([round(float(q),2) for q in v])
                        checks.append(float(v.max()))
                avoid = ["weak","strong","ee","oo","noise","mid","back","thought","liquid","count","dress"]
                avoid += ["slow","goat","oh"] if label=="face" else ["reader","face","ay"]
                background = torch.cat([values[k] for k in avoid])
                rms = float(background.square().mean().sqrt())
                worst = sorted([(round(float(values[s].abs().max()),3),s) for s in avoid],reverse=True)
                scores[label].append(dict(layer=layer,variant=variant,validation=confirmation,
                    median=float(np.median(checks)), rms=rms, strongest=worst[:4],
                    mean_early=float(torch.cat([values[s][idx] for s,idx in early.items()]).mean()),
                    mean_late=float(torch.cat([values[s][idx] for s,idx in late.items()]).mean())))
                axes[f"{label}_{layer}_{variant}"] = [key.numpy(),base.numpy()]
    np.savez(root/"vowel_keys.npz",**axes)
    (out/"vowel_selectivity.json").write_text(json.dumps(scores))
    return {"layers":len(LAYERS)}
