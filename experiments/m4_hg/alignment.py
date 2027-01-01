"""Check the acoustic encoder's time origin against the actual input code index."""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import observations
from phonocode.decoding import seed_everything


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    flow = model.s3gen.flow
    notes = {}
    for n,r in observations().items():
        if n not in ("face","M4_02","M4_01"):
            continue
        codes = torch.tensor([r["codes"]],device=backend.device)
        logged = {}
        def record(key):
            def hook(mod,args,value):
                logged[key] = args[0].detach()[0].clone()
                if key == "embedding":
                    logged["raw"] = value.detach()[0].clone()
                if key == "ff":
                    logged["ffout"] = value.detach()[0].clone()
                if key=="block":
                    logged["blockout"] = value[0].detach()[0].clone()
            return hook
        block = flow.encoder.encoders[1]
        handles = [m.register_forward_hook(record(k)) for k,m in [
            ("embedding",flow.input_embedding),("enc",flow.encoder),
            ("first",flow.encoder.encoders[0]), ("block",block),("residual",block.norm_ff),
            ("ff",block.feed_forward),("proj",flow.encoder_proj)]]
        try:
            seed_everything()
            model.s3gen.inference(speech_tokens=codes,ref_dict=model.conds.gen)
        finally:
            for handle in handles:
                handle.remove()
        L = len(r["codes"])
        notes[n] = {"length":L, "shapes":{k:list(v.shape) for k,v in logged.items()},
                    "code_start": next(j for j in range(len(logged["embedding"])-L+1)
                         if torch.equal(codes[0],logged["embedding"][j:j+L])),
                    "ff_check":float((logged["blockout"]-logged["residual"]-logged["ffout"]).abs().max())}
        for k in ("raw","enc","first","block","residual"):
            a,b = logged["raw"][-L:],logged[k]
            if a.shape[-1] != b.shape[-1]:
                continue
            a = F.normalize(a-a.mean(0))
            b = F.normalize(b-b.mean(0))
            scores = [float((a*b[start:start+L]).sum(-1).mean()) for start in range(len(b)-L+1)]
            notes[n][k] = [scores.index(max(scores)),round(max(scores),3),
                             [round(q,3) for q in scores[-10:]]]
    (out/"alignment.json").write_text(json.dumps(notes))
    return {"samples":len(notes)}
