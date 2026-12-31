"""Export selected immutable activation contrasts. This operation does no synthesis."""
import json

import numpy as np

from experiments.m1.worker import ROOT


def main(backend,payload,out):
    probe = json.loads((ROOT/"runs"/"m1_selectivity"/"selectivity.json").read_text())
    data = np.load(ROOT/"worker"/"m1_probe_cache"/"subspaces.npz")
    result = {}
    for target,layer in payload["channels"]:
        if target not in ("tap","face","goat"):
            raise ValueError(target)
        row, = [r for r in probe[target] if r["layer"]==layer]
        contrast,common = data[f"{layer}_{target}"]
        result[f"{target}_{layer}"] = dict(spare=[r[0] for r in row["free"]],
            contrast=[round(float(v),11) for v in contrast],
            common=[round(float(v),11) for v in common])
    (out/"subspaces.json").write_text(json.dumps(result,separators=(",",":")))
    return {"channels":list(result)}
