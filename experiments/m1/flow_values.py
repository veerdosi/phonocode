"""Export explicit residual differences per unit activation, using the flow probe."""
import json

import numpy as np
from experiments.m1.worker import ROOT

# The shares within each contrast sum to one. Prefer features with activation
# on the connected checks and low spillover into non-target segments.
CHOICES = {
    "tap": (("encoders.1",1969,.55),("up_encoders.0",1504,.45)),
    "face": (("encoders.3",1065,.40),("encoders.4",1804,.25),("up_encoders.0",1318,.35)),
    "goat": (("encoders.1",1199,.45),("encoders.5",1912,.30),("up_encoders.2",594,.25)),
    "whole_face": (("encoders.3",1873,.3),("up_encoders.0",53,.35),("up_encoders.1",1427,.35)),
    "whole_goat": (("encoders.2",233,.35),("up_encoders.2",1719,.65)),
}


def main(backend,payload,out):
    root = ROOT/"runs"/"m1_flow_gates"
    channels = json.loads((root/"channels.json").read_text())
    residuals = np.load(root/"residuals.npz")
    result = {}
    for name, choices in CHOICES.items():
        entries = []
        for layer, col, share in choices:
            info, = [r for r in channels[name] if r["layer"]==layer and r["col"]==col]
            contrast = residuals[name+"/"+layer]*share/info["act"]
            entries.append({"key":"flow.encoder."+layer+".feed_forward.w_2.weight",
                            "col":col, "delta":[round(float(t),10) for t in contrast]})
        result[name] = entries
    (out/"values.json").write_text(json.dumps(result,separators=(",",":")))
    return {"n":len(result)}
