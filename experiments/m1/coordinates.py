"""Read the normalized input to native T3 SwiGLU channels, with no write hooks."""
from collections import defaultdict
import json

import numpy as np
import torch

from experiments.m1.worker import ROOT

PROBES = ("weak","link","strong","cluster","clear","face","ay","dress","mid","ee","goat","oh","back",
          "oo","thought","quick","beat","reader","slow","carry","count","liquid","time","noise")
LAYERS = (16,20,22,23,24,25,26,27,28)


@torch.inference_mode()
def main(backend,payload,out):
    example = {}
    for folder in ("m1_trace_aligned","m1_vowels","m1_connected"):
        example.update(json.loads((ROOT/"runs"/folder/"trace.json").read_text()))
    t3 = backend._runner.model.t3
    cache = {}
    for name in PROBES:
        row = example[name]
        h = defaultdict(list)

        def capture(layer):
            def read(mod,args,out):
                h[layer].append(args[0][0,-1].detach().clone())
            return read

        def capture_ids(mod,args,out):
            h["ids"].append(args[0][0].detach().clone())

        handles = [t3.tfmr.layers[i].mlp.gate_proj.register_forward_hook(capture(i)) for i in LAYERS]
        handles.append(t3.speech_emb.register_forward_hook(capture_ids))
        try:
            backend._runner.synthesize(row["text"])
        finally:
            for hook in handles:
                hook.remove()
        n = len(row["tokens"])
        assert torch.cat(h["ids"])[-n:].tolist() == row["tokens"]
        for layer in LAYERS:
            data = torch.stack(h[layer])[:n].float()
            assert data.shape==(n,1024)
            cache[f"{name}_{layer}"] = data.cpu().numpy()
        print("read",name,n,flush=True)
    # Only the summary leaves scratch. No waveforms or features are needed to
    # apply a compiled static edit.
    target = ROOT/"worker"/"m1_probe_cache"
    target.mkdir(exist_ok=True)
    np.savez_compressed(target/"coordinates.npz",**cache)
    return {"layers":list(LAYERS),"probes":list(PROBES)}
