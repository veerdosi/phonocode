"""Check explicit phonetic contrasts at the native T3 reference projection.

Identify existing projection columns whose *own* output is consistently
aligned with both isolated contrasts. The only contemplated edit is signed
rescaling of the original columns. All calls here are strictly read-only.
"""
import json

import torch
import torch.nn.functional as F

from experiments.m1.acoustic_keys import CENTRAL, ROUND
from experiments.m1.closure import PLAIN, CLUSTER
from experiments.m1.flow_axis import FACE_TAIL, GOAT_TAIL
from experiments.m1.variants import TAPS, LINK
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend,payload,out):
    t3 = backend._runner.model.t3
    perc = t3.cond_enc.perceiver
    projection = perc.attn.proj_out
    W = projection.weight.detach().float()
    examples = {}
    for run in ("m1_trace_aligned","m1_vowels"):
        examples.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))

    def ids(k,g):
        return [examples[k]["tokens"][i] for i in g[k]]
    pairs = {
        "stop":[(PLAIN,TAPS),(CLUSTER,LINK)],
        "front":[(ids(k,CENTRAL),ids(k,FACE_TAIL)) for k in ("ay","face")],
        "round":[(ids(k,ROUND),ids(k,GOAT_TAIL)) for k in ("oh","goat")],
    }
    captured,paths = [],[]
    def read(module,args,res):
        captured.append(args[0][0].detach().float().clone())
    def path(module,args,res):
        paths.append(dict(shape=list(args[0].shape),norm=float(args[0].float().norm())))
    hook = projection.register_forward_hook(read)
    source = perc.attn.to_v.register_forward_hook(path)
    try:
        backend._runner.synthesize(examples["quick"]["text"])
        active = list(captured)
        reference = torch.stack(active).mean(0) if payload.get("shared") else active[0]
        diff = {k:float((v-reference).norm()) for k,v in enumerate(active)}
        meta = list(paths)
        def values(tokens):
            z = t3.speech_emb(torch.tensor([tokens],device=W.device))
            perc(z)
            return captured[-1]
        contrasts = {k:[(values(a)-values(b))@W.T for a,b in examples_]
                     for k,examples_ in pairs.items()}
    finally:
        hook.remove()
        source.remove()
    def unit(v):
        return F.normalize(v.flatten(),dim=0)
    result = {"prefix_calls":diff,"observations":meta,"contrasts":{}}
    for name,(a,b) in contrasts.items():
        # Column contributions to mean cosine change in the original
        # 32-slot representation. No paired corpus, optimization or updates.
        def project(direction):
            return ((direction@W)*reference).sum(0)/direction.norm()
        c,d = project(a),project(b)
        agreement = c*d>0
        if payload.get("shared"):
            for z in active:
                for delta in (a,b):
                    agreement &= (((delta@W)*z).sum(0)*c)>0
        score = torch.minimum(c.abs(),d.abs())*agreement
        columns = score.topk(24).indices
        sign = c[columns].sign()
        predicted = (reference[:,columns]*sign)@W[:,columns].T
        def describe(v):
            return {k:[round(float(unit(v)@unit(r)),3) for r in pair]
                    for k,pair in contrasts.items()}
        result["contrasts"][name] = {
            "agreement":float(unit(a)@unit(b)),
            "reference_fraction":float(predicted.norm()/(reference@W.T).norm()),
            "cosines":describe(predicted),
            "individual_cosines":[describe((z[:,columns]*sign)@W[:,columns].T) for z in active],
            "columns":[[int(i),int(s)] for i,s in zip(columns,sign,strict=True)],
            "relative_norms":[float(predicted.norm()/v.norm()) for v in (a,b)]}
    (out/"register.json").write_text(json.dumps(result,indent=1))
    return {"probes":len(contrasts)}
