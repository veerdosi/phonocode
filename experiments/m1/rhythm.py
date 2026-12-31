"""Does the reference encoder carry within-phrase duration information?

Compare small native semantic-token sequences analytically. In particular,
separate the act of repeating nuclei from the act of adding silence. None
of the constructed lists is passed to synthesis or used as a voice prompt.
"""
import json

import torch
from torch.nn.functional import cosine_similarity

from experiments.m1.worker import ROOT
from experiments.m1.closure import PLAIN, CLUSTER
from experiments.m1.variants import TAPS, LINK


@torch.inference_mode()
def main(backend,payload,out):
    t3 = backend._runner.model.t3
    p = t3.cond_enc.perceiver
    records = {}
    for name in ("m1_trace_aligned","m1_vowels","m1_connected"):
        records.update(json.loads((ROOT/"runs"/name/"trace.json").read_text()))
    ref = json.loads((ROOT/"runs"/"m1_trace"/"trace.json").read_text())["weak"]["speech_ids"][:150]
    a = p.attn
    def encode(ids):
        data = t3.speech_emb(torch.tensor([ids],device=backend.device))
        return p(data)[0].float()

    def repeat(row,phonemes):
        ix = {i//2 for i,s in row["phones"] if s in phonemes}
        return [x for j,x in enumerate(row["tokens"]) for _ in range(1+(j in ix))]

    # Use the native Perceiver directly as a measuring instrument. Reordering
    # is a negative control since this stage has no causal attention mask.
    natural = encode(ref)
    record = {"permutation_difference":float((natural-encode(ref[::-1])).norm()),
              "reference_norm":float(natural.norm())}
    items = ("quick","beat","reader","liquid","slow","carry","time","count")
    groups = {}
    for label,phones in [
        ("weak",{"ə","ɚ","ɐ","ɪ","ʊ"}),
        ("long",{"ɑː","oː","uː","iː","eɪ","oʊ","aɪ","aʊ"}),
        ("stops",{"t","k","p","d","b","ɡ"}),
        ("fricatives",{"s","ʃ","z","v","f","θ","ð"}),
    ]:
        responses = {}
        for k in items:
            r = records[k]
            y = repeat(r,phones)
            if len(y)>len(r["tokens"]):
                responses[k] = encode(y)-encode(r["tokens"])
        groups[label] = responses
    groups["gap"] = {"paced":encode(records["paced"]["tokens"])-encode(records["quick"]["tokens"])}
    groups["stopping"] = {"plain":encode(PLAIN)-encode(TAPS),"cluster":encode(CLUSTER)-encode(LINK)}
    directions = {}
    profiles = {}
    for label,variations in groups.items():
        names = list(variations)
        y = torch.stack(list(variations.values()))
        x = y.flatten(1)
        unit = torch.nn.functional.normalize(x)
        matrix = unit@unit.T
        agreement = matrix[torch.triu_indices(len(y),len(y),1).unbind()]
        directions[label] = unit[0].reshape_as(natural)
        profiles[label] = dict(keys=names,norm=[round(float(v),2) for v in x.norm(dim=1)],
            agreement=round(float(agreement.mean()),3) if len(y)>1 else None,
            agreement_first=[round(float(v),3) for v in matrix[0]],
            shared=round(float(y[0].mean(0).norm()*len(natural)**.5/y[0].norm()),3),
            top=y[0].norm(dim=1).topk(5).indices.tolist())
    for label,axis in directions.items():
        profiles[label]["cross"] = {k:round(float((axis*other).sum()),3)
                                     for k,other in directions.items() if k!=label}
    record["contrasts"] = profiles
    record["projection"] = list(a.proj_out.weight.shape)
    # Confirm the native path is actually evaluated on an ordinary utterance.
    seen = []
    def observe(mod,args,y):
        seen.append((args[0].detach().clone(),y.detach().clone()))
    handle = a.proj_out.register_forward_hook(observe)
    try:
        backend._runner.synthesize(records["quick"]["text"])
    finally:
        handle.remove()
    record["observed"] = [list(y.shape) for x,y in seen]
    if seen:
        inp,res = seen[0]
        record["projection_input_norm"] = float(inp.norm())
        record["projection_output_norm"] = float(res.norm())
        record["comparison_to_reference"] = float(cosine_similarity(res[0].flatten(),natural.flatten(),dim=0))
    (out/"rhythm.json").write_text(json.dumps(record,indent=1))
    return {"contrasts":len(groups)}
