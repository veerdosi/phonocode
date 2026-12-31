"""Quantify native text-alignment contributions on the unmodified timing pair."""
from collections import defaultdict
import json

import torch

from experiments.m1.worker import ROOT

HEADS = ((6,9),(9,2),(12,15),(13,11),(14,12))


@torch.inference_mode()
def main(backend,payload,out):
    t3 = backend._runner.model.t3
    sample = json.loads((ROOT/"runs"/"m1_timing"/"timing.json").read_text())
    results = {}
    for run in ("m1_trace_aligned","m1_vowels"):
        probe = json.loads((ROOT/"runs"/run/"trace.json").read_text())
        for name,row in probe.items():
            if name not in sample:
                continue
            values = defaultdict(list)
            def watch(layer):
                def capture(mod,args,output):
                    values[layer].append(args[0][0,-1,:].detach().clone())
                return capture
            handles = [t3.tfmr.layers[i].self_attn.o_proj.register_forward_hook(watch(i)) for i,_ in HEADS]
            try:
                backend._runner.synthesize(row["text"])
            finally:
                for h in handles:
                    h.remove()
            heads = {}
            for i,j in HEADS:
                ranks = sample[name]["ranked"]
                head = next(r for r in ranks if r["layer"]==i and r["head"]==j)
                w = t3.tfmr.layers[i].self_attn.o_proj.weight[:,64*j:64*(j+1)]
                x = torch.stack(values[i])[:,64*j:64*(j+1)]
                assert x.shape[0]==len(head["position"])
                positions = torch.tensor(head["position"],device=x.device)
                # Differences of attended centroids reflect word advancement.
                advance = positions.diff()[3:-3]
                values_amp = x.diff(dim=0)[3:-3]
                swing = values_amp.square().mean(0).sqrt()*w.norm(dim=0)
                advance_amp = (values_amp.abs()*advance.abs()[:,None]).mean(0)*w.norm(dim=0)
                corr = torch.corrcoef(torch.stack([advance.abs(),(values_amp@w.T).norm(dim=-1)]))[0,1]
                top = advance_amp.topk(12).indices
                heads[f"{i}.{j}"] = dict(top=top.tolist(),switch=advance_amp[top].tolist(),
                                          swing=swing[top].tolist(),corr=round(corr.item(),3),
                                          contribution=float((x@w.T).norm(dim=-1).mean()))
            results[name] = heads
    (out/"tempo.json").write_text(json.dumps(results))
    return {"sentences":len(results)}
