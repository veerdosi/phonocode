"""Compile a small selection of the read-only acoustic contrasts."""
import json
import numpy as np

from experiments.m1.worker import ROOT


CHOICES = {
    "face_onset":("up_encoders.1",0),
    "face_tail":("up_encoders.2",0),
    "face_whole":("up_encoders.1",1),
    "goat_onset":("encoders.5",0),
    "goat_tail":("up_encoders.1",2),
    "goat_whole":("encoders.5",1),
}


def main(backend,payload,out):
    data = np.load(ROOT/"worker"/"m1_probe_cache"/"acoustic_keys.npz")
    stats = json.loads((ROOT/"runs"/"m1_acoustic_keys"/"response.json").read_text())
    result = {}
    for name,(layer,slot) in CHOICES.items():
        row, = [r for r in stats[name] if r["layer"]==layer]
        assert row["method"]=="silu"
        info = {k:row[k] for k in ("layer","slope","threshold","denom")}
        info["unit"] = row["free"][slot]
        for key,arr in zip(("contrast","center","steady"),data[f"{layer}_{name}"],strict=True):
            info[key] = [round(float(v),10) for v in arr]
        result[name] = info
    if payload.get("release"):
        # The same SiLU threshold as in the vowel probe. Anchor on the CTC
        # release frame in the earliest upsampling block, before aspiration.
        tag = "up_encoders.0_0"
        meta = json.loads((ROOT/"runs"/"m1_release"/"release.json").read_text())[tag]
        data = np.load(ROOT/"worker"/"m1_probe_cache"/"release.npz")
        info = {k:result["face_tail"][k] for k in ("slope","threshold","denom")}
        info.update(layer="up_encoders.0",unit=meta["free"][0])
        for key,arr in zip(("contrast","center","steady"),data[tag],strict=True):
            info[key] = [round(float(v),10) for v in arr]
        result["release"] = info
    (out/"acoustic_axes.json").write_text(json.dumps(result,separators=(",",":")))
    return {"components":list(result)}
