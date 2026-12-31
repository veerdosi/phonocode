"""Measure phonetic contrast retention in the T3 conditioning projection."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend, payload, out):
    t3 = backend._runner.model.t3
    vocab = backend._build_asr_evaluator().ctc_ipa.processor.tokenizer.get_vocab()
    ipa = {k:v for k,v in vocab.items() if k in {"t","ʈ","ɖ","ɾ","e","eː","o","oː","eɪ","oʊ","əʊ","ɛ","ɛː"}}
    result = {"ipa":ipa}
    (out/"condition.json").write_text(json.dumps(result,ensure_ascii=False))
    p = t3.cond_enc.perceiver
    info = {}
    samples = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        samples.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    def embed(x):
        ids = torch.tensor([x],device=backend.device)
        x = t3.speech_emb(ids)
        y = p(x)
        return y[0].float()
    codes = {}
    for name in ["weak","strong","link","clear","quick","paced","face","dress","goat","thought","ay","ee","oh","oo","beat"]:
        ids = samples[name]["tokens"]
        codes[name] = embed(ids)
    for a,b in [("weak","strong"),("link","clear"),("quick","paced"),("face","dress"),("goat","thought"),("ay","ee"),("oh","oo")]:
        x,y = codes[a],codes[b]
        dx = x-y
        common = dx.mean(0)
        # Test permutation sensitivity, not a new utterance.
        reverse = embed(samples[a]["tokens"][::-1])
        info[a] = dict(norm=x.norm().item(),diff=dx.norm().item(),shuffled=(x-reverse).norm().item(),
                       common_fraction=(common.norm()*len(dx)**.5/dx.norm()).item(),
                       strongest=dx.norm(dim=-1).topk(5).indices.tolist())
    result["contrast"] = info
    result["tap_agreement"] = F.cosine_similarity((codes["weak"]-codes["strong"]).flatten(),
                                                  (codes["link"]-codes["clear"]).flatten(),dim=0).item()
    (out/"condition.json").write_text(json.dumps(result,ensure_ascii=False))
    return {"pairs":len(info)}
