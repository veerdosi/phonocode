"""Inspect flow velocities and the resulting speech mel at the same nucleus landmarks."""
import json

import numpy as np
import torch

from experiments.m1.worker import ROOT
from phonocode.decoding import seed_everything


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    s3 = model.s3gen
    shapes,cache = {},{}
    rows = {}
    for folder in ("m1_trace_aligned","m1_vowels","m1_connected"):
        rows.update(json.loads((ROOT/"runs"/folder/"trace.json").read_text()))
    for name in ("face","ay","dress","mid","ee","goat","oh","thought","oo","back","weak",
                 "strong","cluster","reader","slow","noise","liquid"):
        ids = torch.tensor([rows[name]["tokens"]],device=backend.device)
        n = ids.numel()*2
        hidden, mels = [], []
        def capture_velocity(module,args,output):
            # Record only the first item of the stock flow call.
            hidden.append(args[0][0].detach().clone())
        def capture_mel(module,args,output):
            mels.append(args[0][0].detach().clone())
        handles = [s3.flow.decoder.estimator.final_proj.register_forward_hook(capture_velocity),
                   s3.mel2wav.conv_pre.register_forward_hook(capture_mel)]
        try:
            seed_everything()
            s3.inference(speech_tokens=ids,ref_dict=model.conds.gen)
        finally:
            for hook in handles:
                hook.remove()
        h = torch.stack(hidden)
        z = mels[0]
        shapes[name] = [n,list(h.shape),list(z.shape)]
        (out/"spectral.json").write_text(json.dumps(shapes))
        assert h.shape[1]==256 and z.shape[0]==80
        assert h.shape[-1]>=n+314 and h.shape[-1]<=n+322
        assert z.shape[-1]>=n-4 and z.shape[-1]<=n+4
        cache[name+"_hidden"] = h[:,:,314:314+n].transpose(1,2).float().cpu().numpy()
        cache[name+"_mel"] = z[:,:n].T.float().cpu().numpy()
    np.savez_compressed(out/"spectral.npz",**cache)
    return {"lines":len(shapes)}
