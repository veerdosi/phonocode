"""Read-only selectivity check on the inputs to the S3Gen speech-encoder FFNs."""
from collections import defaultdict
import json

import numpy as np
import torch
import torch.nn.functional as F

from experiments.m1.flow_axis import FACE_MID, FACE_TAIL, GOAT_MID, GOAT_TAIL, STEADY_BACK
from experiments.m1.flow_gates import PROBES
from experiments.m1.pivot import NEUTRAL, guarded_axis
from experiments.m1.vowel_selectivity import CHECK, merge
from experiments.m1.worker import ROOT
from phonocode.decoding import seed_everything

LOW = {"mid":[3,4,19,20,21,30,31,32,43,44]}
HIGH = {"ee":[5,6,12,13,27,28,29,50,51,60,61,62,66,67]}
CENTRAL = {"ay":[7,8,20,21,34,35,46,47,70,81,82],"face":[6,20,41,42,66,67]}
ROUND = {"goat":[4,20,35,36,61],"oh":[11,22,23,24,25,45,46,51]}


def capture(model,examples,modules,backend,names=(*PROBES,"quick")):
    result = defaultdict(dict)
    for name in names:
        codes = torch.tensor([examples[name]["tokens"]],device=backend.device)
        handles = []
        def watch(k,field):
            size = codes.numel()*(2 if k.startswith("up_") else 1)
            def get(mod,args,out):
                x = args[0].detach()[0]
                if len(x)-size != (314 if k.startswith("up_") else 157):
                    raise ValueError((k,x.shape))
                result[k][name+"_"+field] = x[-size:].float().cpu()
                if field=="x":
                    result[k][name+"_z"] = out.detach()[0,-size:].float().cpu()
            return get
        try:
            for k,m in modules.items():
                handles += [m.feed_forward.w_1.register_forward_hook(watch(k,"x")),
                            m.feed_forward.w_2.register_forward_hook(watch(k,"act")),
                            m.norm_ff.register_forward_hook(watch(k,"h"))]
            seed_everything()
            model.s3gen.inference(speech_tokens=codes,ref_dict=model.conds.gen)
        finally:
            for hook in handles:
                hook.remove()
    return result


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    encoder = model.s3gen.flow.encoder
    modules = {f"{attr}.{i}":m for attr in ("encoders","up_encoders")
               for i,m in enumerate(getattr(encoder,attr))}
    examples = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        examples.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    root = ROOT/"worker"/"m1_probe_cache"
    cache = capture(model,examples,modules,backend)
    output,axes = defaultdict(list),{}
    for layer,block in modules.items():
        batch = cache[layer]
        stride = 2 if layer.startswith("up_") else 1
        z,h = batch["face_z"],batch["face_act"]
        options = {"silu":F.silu,"relu":F.relu,"gelu":F.gelu}
        err = {k:float((fn(z)-h).abs().max()) for k,fn in options.items()}
        method = min(err,key=err.get)
        if err[method]>.001:
            (out/"activation.json").write_text(json.dumps(err))
            raise ValueError((layer,err))
        act_fn = options[method]
        x = {k:batch[k+"_x"].double() for k in (*PROBES,"quick")}
        residual = {k:batch[k+"_h"].double() for k in x}
        def center(rows,table=x):
            return torch.cat([table[name].reshape(-1,stride,512)[idx].reshape(-1,512)
                              for name,idx in rows.items()]).mean(0)
        background = ["weak","strong","cluster","dress","ee","oo","thought","mid","back","link"]
        isolated = [*background,"face","goat","ay","oh"]
        activation = torch.cat([batch[k+"_act"] for k in isolated])
        w = block.feed_forward
        value = w.w_2.weight.float().cpu().norm(dim=0)
        bound = w.w_1.weight.float().cpu().norm(dim=1)*value
        energy = activation.square().mean(0).sqrt()*value
        free = (energy/energy.median()+bound/bound.median()).argsort()[:5]
        base = [x[k].mean(0) for k in background] + [center(g) for g in NEUTRAL+[HIGH,LOW,STEADY_BACK]]
        for label,a,b,c,d,mid in [("face",FACE_MID,FACE_TAIL,GOAT_MID,GOAT_TAIL,CENTRAL),
                                  ("goat",GOAT_MID,GOAT_TAIL,FACE_MID,FACE_TAIL,ROUND)]:
            protect = [*base,center(c),center(d)]
            target = center(mid,residual)
            # A sustained mid-height target, in the residual space where the
            # native FFN already deposits its update.
            neutral = (.52*center(LOW,residual)+.48*center(HIGH,residual)
                       if label=="face" else center(STEADY_BACK,residual))
            for part,group,avoid in [("onset",a,[center(b)]),("tail",b,[center(a)]),
                                     ("whole",merge(a,b),[])]:
                key = guarded_axis(center(group),protect+avoid)
                slope,threshold = 9.,.5
                denom = float(act_fn(torch.tensor(slope*(1-threshold))))
                response = {k:act_fn(slope*(v@key-threshold))/denom for k,v in x.items()}
                peaks = []
                check = {}
                for name,words in CHECK[label].items():
                    y = response[name].reshape(-1,stride).mean(1)
                    check[name] = []
                    for first,last in words:
                        score = float(y[first:last+1].max())
                        peaks.append(score)
                        check[name].append(round(score,2))
                controls = background+["noise","liquid"]+(["slow"] if label=="face" else ["reader"])
                off = torch.cat([response[k] for k in controls])
                highest = sorted([(round(float(response[k].max()),2),k) for k in controls],reverse=True)
                info = dict(layer=layer,method=method,free=free.tolist(),check=check,
                    median=float(np.median(peaks)),rms=float(off.square().mean().sqrt()),
                    worst=highest[:3],energy=[round(float(e),3) for e in energy[free]/energy.median()],
                    slope=slope,threshold=threshold,denom=denom)
                output[label+"_"+part].append(info)
                origin = center(group,residual)
                axes[f"{layer}_{label}_{part}"] = torch.stack([key,target-origin,neutral-origin]).numpy()
    np.savez(root/"acoustic_keys.npz",**axes)
    (out/"response.json").write_text(json.dumps(output,indent=1))
    return {"layers":len(modules)}
