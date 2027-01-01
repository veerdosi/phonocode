"""Read-only S3Gen diagnostics on native T3 output, after autoregression ends.

Use M1's 157-frame prefill convention and check it again at each layer.
All calibration comes from this frozen model's own short carrier utterances.
"""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import observations
from experiments.m4_hg.trace import CACHE
from phonocode.decoding import seed_everything


def layers(model):
    enc = model.s3gen.flow.encoder
    return {f"{kind}.{i}": block for kind in ("encoders","up_encoders")
            for i, block in enumerate(getattr(enc,kind))}


@torch.inference_mode()
def main(backend,payload,out):
    obs = observations(payload.get("sets", ("m4_trace","m4_cal")))
    model = backend._runner.model
    modules = layers(model)
    folder = CACHE / out.name
    folder.mkdir(exist_ok=True)
    summary = {}
    samples = {k:{} for k in modules}
    for n,row in obs.items():
        codes = torch.tensor([row["codes"]], device=backend.device)
        handles = []
        def capture(k,field):
            stride = 2 if k.startswith("up_") else 1
            def save(module,args,output):
                def measured(y):
                    if len(y)!=1 or len(y[0])!=stride*(157+codes.numel()):
                        raise ValueError((k,n,y.shape,codes.shape))
                    return y[0,-stride*codes.numel():].detach().float().cpu().clone()
                s = samples[k].setdefault(n,{})
                if field in s:
                    raise ValueError("Repeated encoder call")
                s[field] = measured(args[0])
                if field=="input":
                    s["pre"] = measured(output)
                    if n=="face":
                        s["prompt"] = args[0][0,:stride*157].detach().float().cpu().clone()
            return save
        try:
            for k,block in modules.items():
                handles.extend([block.feed_forward.w_1.register_forward_hook(capture(k,"input")),
                                block.feed_forward.w_2.register_forward_hook(capture(k,"act")),
                                block.norm_ff.register_forward_hook(capture(k,"residual"))])
            seed_everything()
            model.s3gen.inference(speech_tokens=codes,ref_dict=model.conds.gen)
        finally:
            for hook in handles:
                hook.remove()
    for k,block in modules.items():
        z = samples[k]
        pre,act = z["face"]["pre"],z["face"]["act"]
        error = float((F.silu(pre)-act).abs().max())
        if error > .001:
            raise ValueError("Unexpected FFN activation")
        ff = block.feed_forward
        x = torch.cat([s["act"] for n,s in z.items() if n in ("M4_01","M4_02",
            "price","dress","eng","front","nasal","end","negative","open")])
        value = ff.w_2.weight.cpu().norm(dim=0)
        energy = x.square().mean(0).sqrt()*value
        spike = x.abs().amax(0)*value
        bound = ff.w_1.weight.cpu().norm(dim=1)*value
        cost = sum(u/u.median() for u in [energy,spike,bound])
        idx = cost.argsort()[:8].tolist()
        info = dict(silu_error=error, free=idx, cost=[round(float(cost[j]),3) for j in idx],
                    structure=str(block.norm_ff),ff=str(ff),norms={})
        for field in ("input","residual"):
            a = z["M4_02"][field]
            info["norms"][field] = [float(a.mean(0).norm()),float(a.norm(dim=1).mean())]
        summary[k] = info
        data = {n:{i:t for i,t in s.items() if i in ("input","residual","prompt")} for n,s in z.items()}
        torch.save(data,folder/(k+".pt"))
    (out/"layers.json").write_text(json.dumps(summary,indent=2))
    return {"layers":len(modules), "examples":len(obs)}
