"""Acoustic phase selectivity after T3. No textual address is available here."""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import VOWEL, project_off
from experiments.m4_hg.trace import CACHE
from experiments.m4_hg.worker import ROOT

# 25 Hz decisions aligned by the consonant landmarks. Onset, glide, closure.
PHASES = {
    "M4_02": ((23,), (24,25), (26,27)),
    "h1": ((15,), (16,17), (18,19,20)),
    "h2": ((10,), (11,12), (13,)),
    "h3": ((12,), (13,14,15,16), (17,18)),
    "M4_01": ((73,), (74,75,76), (77,78)),
    "eng": ((14,), (15,), (16,17)),
    "face": ((16,), (17,), (18,)),
    "e1": ((13,), (14,), (15,16)),
    "e2": ((15,), (16,), (17,18)),
    "e3": ((13,), (14,15), (16,17)),
    "price": ((15,), (16,), (17,)),
    "decoy": ((16,17), (18,19,20), (21,22)),
    "front": ((10,), (11,), (12,13)),
    "nasal": ((9,), (10,11), (12,13)),
    "end": ((5,), (6,), (7,)),
}
FOCUS = ("M4_02", "h1")
GUARD = ("M4_01","eng","face","e1","e2","e3","price","decoy","front","nasal")
BACKGROUND = FOCUS + GUARD + ("negative","open","end","dress")
SOURCE = ROOT / "runs" / "m4_flow" / "layers.json"


def load(k):
    stride = 2 if k.startswith("up_") else 1
    samples = torch.load(CACHE/"m4_flow"/(k+".pt"),weights_only=True,map_location="cpu")
    x = {n:r["input"].double().reshape(-1,stride,512) for n,r in samples.items()}
    x["prompt"] = samples["face"]["prompt"].double().reshape(-1,stride,512)
    h = {n:r["residual"].double().reshape(-1,stride,512) for n,r in samples.items()}
    return x,h


def stack(x,names,p):
    return torch.cat([x[n][list(PHASES[n][p])].flatten(0,1) for n in names])


def mean(x,names,p):
    return stack(x,names,p).mean(0)


def keys(x):
    bg = torch.cat([x[n].flatten(0,1) for n in (*BACKGROUND,"prompt")])
    common = bg.mean(0)
    diffs = bg-common
    modes = torch.linalg.eigh(diffs.T @ diffs)[1][:,-64:].T
    constant = project_off(common, list(modes))
    constant = constant / (constant @ common)
    base = [common, x["prompt"].mean((0,1)), *list(modes[-12:])]
    # English main, English mine and the front-vowel anchors are distinct
    # protectors. The target is not a blanket /ai/ to /e/ conversion.
    for phase in range(3):
        base.extend(mean(x,names,phase) for names in [
            GUARD[:3], GUARD[3:6], ("price","decoy"), ("front","nasal")])
    base.extend([torch.stack([x[n][VOWEL[n]-j].mean(0) for n in FOCUS]).mean(0)
                 for j in (1,2)])
    base.extend([x[n][PHASES[n][2][-1]+1].mean(0) for n in FOCUS])
    vectors = []
    for p in range(3):
        targets = stack(x, FOCUS, p)
        mid = targets.mean(0)
        protect = base + list(targets-mid)
        for phase in range(3):
            if phase != p:
                protect.extend(stack(x,FOCUS,phase).unbind())
        key = project_off(mid,protect)
        vectors.append(key/(key@mid))
    return torch.stack(vectors),constant


def values(h):
    center = mean(h, ("front","nasal"), 0)
    pre_n = mean(h, ("front","nasal"), 1)
    sustained = mean(h, ("end",), 1)
    # Keep some nasal resonance as the vowel approaches the following word.
    goals = [.85*center+.15*sustained, .65*pre_n+.35*sustained,
             .80*pre_n+.20*sustained]
    return torch.stack([goal-mean(h,FOCUS,p) for p,goal in enumerate(goals)])


def report(x, key, b):
    r = {}
    for n,rows in x.items():
        strength = (rows @ key.T) - .6*(rows @ b-1)[...,None]
        left = VOWEL.get(n,-100) - 1
        right = left + 7
        mask = torch.ones(len(rows),dtype=torch.bool)
        view = []
        if n in PHASES or n.startswith("S"):
            mask[left:right] = False
            view = strength[left:right].mean(1).T
            view = [[round(y,2) for y in line] for line in view.tolist()]
        bg = strength[mask].flatten(0,1)
        r[n] = {"signal":view, "max": [round(float(y),3) for y in bg.amax(0)]}
    return r


@torch.inference_mode()
def main(backend,payload,out):
    result = {}
    for k in json.loads(SOURCE.read_text()):
        x,h = load(k)
        key,b = keys(x)
        v = values(h)
        result[k] = {"signals":report(x,key,b), "value_norms":v.norm(dim=1).tolist(),
                     "key_norms":key.norm(dim=1).tolist(),"bias":float(b.norm())}
    (out/"segments.json").write_text(json.dumps(result))
    return {"layers":len(result)}


def phases(block, x, h, idx):
    """Three concurrent writes before upsampling. Each sees the original sequence."""
    key, b = keys(x)
    ff = block.feed_forward
    # Fold the native bias into a nearly constant direction of LayerNorm.
    # This keeps thresholds out of the 1D bias and limits perturbation energy.
    bias = ff.w_1.bias[idx].cpu().double()
    slope, threshold = 24., .70
    # Reject high responses on neighboring speech and the reference frames.
    # Avoid the two diagnostic pairs entirely in this construction.
    off = []
    for n in (*BACKGROUND,"prompt"):
        mask = torch.ones(len(x[n]),dtype=torch.bool)
        if n in FOCUS:
            mask[list(sum(PHASES[n],()))] = False
        off.append(x[n][mask].flatten(0,1))
    bg = torch.cat(off)
    group = torch.cat([stack(x,FOCUS,p) for p in range(3)])
    keys2 = []
    for axis in key:
        distractors = bg[bg @ axis > .45]
        # Remove large background responses without changing any phase target.
        if len(distractors):
            _,_,right = torch.linalg.svd(group, full_matrices=False)
            perp = distractors - distractors @ right.T @ right
            coeff = torch.linalg.pinv(perp,rtol=1e-4) @ (distractors @ axis)
            axis = axis - coeff
        keys2.append(axis)
    gate = slope*(torch.stack(keys2) - threshold*b) - bias[:,None]*b
    weights = [p.weight.cpu().double() for p in (ff.w_1,ff.w_2)]
    offsets = [p.bias.cpu().double() for p in (ff.w_1,ff.w_2)]
    def post(z):
        a = F.silu(F.linear(x[z],weights[0],offsets[0]))
        return h[z] + F.linear(a,weights[1],offsets[1])
    residual = {n:post(n) for n in (*FOCUS,"front","nasal","end")}
    change = values(residual)
    gain = torch.tensor([1.,1.,.68],dtype=change.dtype)
    denom = torch.stack([F.silu(stack(x, FOCUS,p)@gate[p]+bias[p]).mean() for p in range(3)])
    columns = (change * (gain/denom)[:,None]).T
    return gate,columns,bias,denom


@torch.inference_mode()
def build(backend, cfg):
    from experiments.m4_hg.flow import layers

    block_name = "encoders.4"
    block = layers(backend._runner.model)[block_name]
    x,h = load(block_name)
    idx = json.loads(SOURCE.read_text())[block_name]["free"][:3]
    gate,values,bias,denom = phases(block,x,h,idx)
    prefix = f"flow.encoder.{block_name}.feed_forward."
    edits = [(prefix+"w_1.weight",0,idx,gate),(prefix+"w_2.weight",1,idx,values)]
    info = dict(layer=block_name, units=idx, norms=values.norm(dim=0).tolist(), response={})
    for n,data in x.items():
        signal = F.silu(data @ gate.T + bias)/denom
        t = VOWEL.get(n,-10)
        mid = signal[t:t+5] if t>0 else signal[:0]
        off = torch.cat([signal[:t],signal[t+5:]]) if t>0 else signal
        info["response"][n] = [round(float(mid.max()),3) if len(mid) else None,
                               round(float(off.abs().max()),3)]
    return {"s3gen.safetensors":edits},info
