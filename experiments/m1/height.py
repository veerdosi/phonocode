"""Readout contrast for mid height with other ternary digits held constant."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m1.nucleus import GROUPS
from experiments.m1.selectivity import channel
from experiments.m1.ternary import neighbors
from experiments.m1.vowel_selectivity import CHECK
from experiments.m1.worker import ROOT


def contrast(w, target, position=2, low=.5):
    prefix = {"face":"front_", "goat":"back_"}[target]
    ids = {i for k,rows in GROUPS.items() if k.startswith(prefix) for i in rows}
    table = w[torch.tensor(neighbors(ids,position))].mean(0)
    # Positive margin over high offglides. A smaller low coefficient
    # permits the lower onsets to survive the edit.
    return table[1] - low*table[0] - (1-low)*table[2]


@torch.inference_mode()
def main(backend,payload,out):
    """Project the fixed, isolated contrasts into the native readout offline."""
    model = backend._runner.model.t3
    weight = model.speech_head.weight.detach().cpu().float()
    gamma = model.tfmr.norm.weight.detach().cpu().float()
    features = np.load(ROOT/"worker"/"m1_probe_cache"/"coordinates.npz")
    groups = json.loads(Path("experiments/m1/vowel_keys.json").read_text())
    results = {}
    for tag, specification in groups.items():
        target, layer, stage = tag.split("_")
        k,c = [torch.tensor(specification[key]) for key in ("contrast","common")]
        gate, up = channel(k,c,.39,12.,.35)
        windows = CHECK[target]
        x = {}
        for name in (*windows,"ee","oo","weak","noise","dress","back","mid","count","liquid"):
            v = torch.from_numpy(features[f"{name}_{layer}"]).float()
            x[name] = F.silu(v@gate)*(v@up)
        # The count and liquid controls contain accidental FACE tokens.
        inside = torch.cat([x[name][a:b+1] for name,spans in windows.items() for a,b in spans])
        other = torch.cat([x[name] for name in x if name not in windows])
        report = dict(response={name:[[round(float(v),3) for v in x[name][a:b+1]]
                                    for a,b in spans] for name,spans in windows.items()},
                      mean=float(inside.mean()), rms=float(other.square().mean().sqrt()),
                      high_rms=float(torch.cat([x["ee"],x["oo"]]).square().mean().sqrt()))
        results[tag] = report
    # Compare the direction against the known speech output rows. These
    # describe a static readout margin, without running an edited model.
    for target in ("face","goat"):
        projections = {}
        for d in (2,3,4,5):
            for low in (.5,.2):
                axis = F.normalize(contrast(weight,target,d,low)*gamma,dim=0)
                projected = weight[:6561] @ (axis*gamma)
                projections[f"{d}_{low}"] = {
                    key:round(float(projected[list(ids)].mean()),4) for key,ids in GROUPS.items()}
        results[target] = projections
    (out/"height.json").write_text(json.dumps(results,indent=1))
    return {"channels":len(groups)}
