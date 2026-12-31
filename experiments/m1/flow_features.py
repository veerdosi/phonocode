"""Inspect contextualized acoustic frame features with the base S3Gen only."""
import json
import numpy as np
import torch
from experiments.m1.worker import ROOT
from phonocode.decoding import seed_everything


@torch.inference_mode()
def main(backend, payload, out):
    model = backend._runner.model
    s3 = model.s3gen
    result = {}
    cache = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        rows = json.loads((ROOT/"runs"/run/"trace.json").read_text())
        for name,row in rows.items():
            if name not in ("face","dress","goat","thought","ay","oh","ee","oo","back","mid","reader","slow","weak","strong","liquid","noise"):
                continue
            tokens = torch.tensor([row["tokens"]],device=backend.device)
            frames = []
            def capture(module,args,output):
                frames.append((args[0].detach().clone(),output.detach().clone()))
            hook = s3.flow.encoder_proj.register_forward_hook(capture)
            try:
                seed_everything()
                s3.inference(speech_tokens=tokens,ref_dict=model.conds.gen)
            finally:
                hook.remove()
            x,z = frames[0]
            result[name] = dict(n=tokens.numel(),shapes=[list(x.shape),list(z.shape)],
                                offset=x.shape[1]-2*tokens.numel(),calls=len(frames))
            cache[name] = x[0,-2*tokens.numel():].cpu().float().numpy()
    np.savez_compressed(out/"acoustic_cache.npz",**cache)
    (out/"shape.json").write_text(json.dumps(result,indent=1))
    return result["face"]
