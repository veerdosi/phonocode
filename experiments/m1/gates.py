"""Localize selective SwiGLU coordinates on isolated phonetic contrasts."""
from collections import defaultdict
import json
import torch
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend, payload, out):
    runner = backend._runner
    t3 = runner.model.t3
    examples = {}
    for name in ("m1_trace_aligned","m1_vowels","m1_connected"):
        examples.update(json.loads((ROOT/"runs"/name/"trace.json").read_text()))
    keys = ["weak","strong","cluster","link","liquid","count","face","dress","ay","goat","oh","noise","reader","slow"]
    labels = []
    activations = defaultdict(list)
    residual = []
    for key in keys:
        example = examples[key]
        values = defaultdict(list)
        handles = []

        def watch(i):
            def capture(_mod,args,_output):
                values[i].append(args[0][0,-1].clone())
            return capture

        def capture_residual(_mod,args,_output):
            values["h"].append(args[0][0,-1].clone())

        def capture_tokens(_mod,args,_output):
            values["tokens"].append(args[0][0].clone())

        try:
            for i in range(12,30):
                handles.append(t3.tfmr.layers[i].mlp.down_proj.register_forward_hook(watch(i)))
            handles.append(t3.tfmr.norm.register_forward_hook(capture_residual))
            handles.append(t3.speech_emb.register_forward_hook(capture_tokens))
            runner.synthesize(example["text"])
        finally:
            for h in handles:
                h.remove()
        n = len(example["tokens"])
        assert torch.cat(values["tokens"])[-n:].tolist() == example["tokens"], key
        for i in range(12,30):
            activations[i].append(torch.stack(values[i][:n]))
        residual.append(torch.stack(values["h"][:n]))
        phones = {f//2:p for f,p in example["phones"]}
        for j,t in enumerate(example["tokens"]):
            labels.append((key,j,phones.get(j,""),t))
        print("gate probe",key,n,flush=True)

    result = {}
    for target, keys_train, positive in [
        ("tap", ["weak","link"], {"ɾ"}), ("face",["face","ay"],{"eɪ"}),
        ("goat",["goat","oh"],{"oʊ"}), ("stop",["strong","cluster"],{"t"})]:
        foreground = [i for i,(k,j,p,t) in enumerate(labels) if k in keys_train and p in positive]
        context = [i for i,(k,j,p,t) in enumerate(labels) if k in keys_train+["strong","cluster","dress","noise"] and p not in positive]
        scores = []
        for layer, pieces in activations.items():
            x = torch.cat(pieces)
            assert x.ndim == 2, x.shape
            a = x[foreground]
            b = x[context]
            # Rank by excess activation relative to non-target RMS. No fitted map.
            mean = a.mean(0)
            signed = a*mean.sign()
            score = (signed.mean(0)+signed.median(0).values)*0.5/(b.square().mean(0).sqrt()+1e-6)
            for idx in score.topk(3).indices.tolist():
                col = x[:,idx]*mean[idx].sign()
                top = col.topk(16).indices.tolist()
                scores.append(dict(layer=layer,idx=idx,score=score[idx].item(),
                                   average=mean[idx].item(),top=[labels[i] for i in top],
                                   magnitude=col[top].tolist(),
                                   examples={k:[round(col[i].item(),4) for i,(name,j,p,t) in enumerate(labels)
                                                if name==k and p in positive] for k in keys}))
        result[target] = sorted(scores,key=lambda r:-r["score"])[:12]
    result["residual_rms"] = torch.cat(residual).square().mean().sqrt().item()
    (out/"features.json").write_text(json.dumps(result,ensure_ascii=False))
    return {"positions":len(labels)}
