"""Read the motion of the vowel envelope at the frozen flow velocity projection."""
import json

import numpy as np
import torch

from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL, STEADY_BACK
from experiments.m1.pivot import GUARD, NEUTRAL, guarded_axis
from experiments.m1.worker import ROOT


def band(delta,lo,hi):
    # Bin numbers follow the native 80-channel mel representation. Remove
    # common level and fine harmonic ripples. Leave the extremes untouched.
    i = torch.arange(len(delta))
    window = torch.minimum((i-lo)/4, (hi-i)/4).double().clamp(0,1)
    smooth = torch.nn.functional.avg_pool1d(delta[None,None],3,stride=1,padding=1).flatten()
    return window*(smooth - window.dot(smooth)/window.sum())


@torch.inference_mode()
def main(backend,payload,out):
    arrays = np.load(ROOT/"runs"/"m1_spectral"/"spectral.npz")
    native = {key:torch.from_numpy(arrays[key]).double() for key in arrays}
    h = {k[:-7]:z.mean(0) for k,z in native.items() if k.endswith("_hidden")}
    mels = {k[:-4]:z for k,z in native.items() if k.endswith("_mel")}

    def average(x, group):
        return torch.cat([x[k].reshape(-1,2,x[k].shape[-1])[idx].flatten(0,1)
                          for k,idx in group.items()]).mean(0)

    def mean(a):
        return average(h,a)

    # Protect high, low, rhotic and unstressed reference phones as well as
    # the common direction at each time in the flow. Avoid a loudness change.
    nuisance = [mean(g) for g in NEUTRAL+GUARD+[STEADY_BACK]]
    anchors = ("weak","strong","mid","back","dress","thought","ee","oo")
    nuisance.extend([h[k].mean(0) for k in anchors])
    shared = torch.cat([native[k+"_hidden"] for k in anchors],dim=1).mean(1)
    nuisance.extend(shared.unbind(0))
    result = {}
    for name,a,b,c,d in (("face",FACE_MID,FACE_TAIL,GOAT_MID,GOAT_TAIL),
                          ("goat",GOAT_MID,GOAT_TAIL,FACE_MID,FACE_TAIL)):
        ha,hb = mean(a),mean(b)
        # Linear response of -0.45 on opening and +0.55 on closing.
        key = guarded_axis(hb-ha,nuisance+[.55*ha+.45*hb,mean(c),mean(d)])
        motion = average(mels,b)-average(mels,a)
        envelope = band(motion,5,54 if name=="face" else 44)
        check = {}
        for k,z in h.items():
            q = z @ key
            coarse = q.reshape(-1,2).mean(1)
            check[k] = dict(rms=float(q.square().mean().sqrt()),
                            high=[(i,round(float(coarse[i]),2)) for i in coarse.topk(5).indices.tolist()],
                            low=[(i,round(float(coarse[i]),2)) for i in (-coarse).topk(5).indices.tolist()])
        result[name] = dict(motion=motion.tolist(),envelope=envelope.tolist(),key=key.tolist(),
                            norm=float(key.norm()*envelope.norm()),response=check,
                            calibration=[float(ha@key),float(hb@key)])
    (out/"spectrum.json").write_text(json.dumps(result))
    return {"components":len(result)}
