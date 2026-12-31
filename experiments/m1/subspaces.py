"""Export selected immutable activation contrasts. This operation does no synthesis."""
import json

import numpy as np

from experiments.m1.worker import ROOT


def main(backend,payload,out):
    probe = json.loads((ROOT/"runs"/"m1_selectivity"/"selectivity.json").read_text())
    phases = payload.get("phases",False)
    name = "vowel_keys" if phases else "subspaces"
    data = np.load(ROOT/"worker"/"m1_probe_cache"/(name+".npz"))
    result = {}
    for target,layer,*phase in payload["channels"]:
        if target not in ("tap","face","goat"):
            raise ValueError(target)
        if phases != bool(phase) or phase and phase[0] not in ("early","tail","whole"):
            raise ValueError(phase)
        tag = "_".join([target,str(layer),*phase])
        row, = [r for r in probe[target] if r["layer"]==layer]
        contrast,common = data[tag if phases else f"{layer}_{target}"]
        result[tag] = dict(spare=[r[0] for r in row["free"]],
            contrast=[round(float(v),11) for v in contrast],
            common=[round(float(v),11) for v in common])
    (out/(name+".json")).write_text(json.dumps(result,separators=(",",":")))
    return {"channels":list(result)}
