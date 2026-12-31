"""Read-only alignment microscope. Reconstruct causal attention on emitted prefixes."""
import json
import math
import torch
from eval.eval_dev import save_wav
from experiments.m1.trace import spikes


@torch.inference_mode()
def main(backend, payload, out):
    runner = backend._runner
    t3 = runner.model.t3
    cfg = t3.tfmr.config
    report = {}
    rotary = getattr(t3.tfmr, "rotary_emb", None)
    if rotary is not None:
        report["freq"] = rotary.inv_freq.tolist()
    for key in ("speech_pos_emb", "text_pos_emb", "speech_emb", "text_emb"):
        mod = getattr(t3,key)
        w = next(mod.parameters()).detach().float()
        report[key] = {"shape":list(w.shape), "norm":float(w.norm(dim=-1).mean()),
                       "lag":[float((w[i:200+i]-w[:200]).norm(dim=-1).mean()) for i in (1,2,5,10,20,50)]}
    (out/"positions.json").write_text(json.dumps(report))
    asr = backend._build_asr_evaluator()
    result = {}
    for name,line in {"quick":"We can take the train to the city for the day.",
                      "paced":"We can take the train, to the city, for the day.",
                      "beat":"The boy can go to the shop for a cup of tea."}.items():
        inputs, ids, handles = [], [], []

        def capture(_mod,args,kwargs):
            inputs.append(kwargs["inputs_embeds"][0].detach().clone())

        def text_capture(_mod,args,out):
            ids.append(args[0][0].tolist())

        try:
            handles.append(t3.tfmr.register_forward_pre_hook(capture,with_kwargs=True))
            handles.append(t3.text_emb.register_forward_hook(text_capture))
            wav, sr, _ = runner.synthesize(line)
        finally:
            for h in handles:
                h.remove()
        save_wav(out/"wavs"/(name+".wav"),wav,sr)
        x = torch.cat(inputs).unsqueeze(0)
        prefix = len(inputs[0])
        txt = ids[0]
        begin = prefix-1-len(txt)
        output = t3.tfmr(inputs_embeds=x,output_attentions=True,use_cache=False)
        all_heads = []
        for i, a in enumerate(output.attentions):
            attention = a[0,:,prefix-1:,begin:prefix-1].float()
            mass = attention.sum(-1)
            weights = attention/(mass[:,:,None]+1e-9)
            center = weights @ torch.arange(len(txt),device=x.device,dtype=torch.float)
            for j,c in enumerate(center.cpu()):
                time = torch.arange(len(c),dtype=torch.float)
                r = torch.corrcoef(torch.stack([time,c]))[0,1].item()
                strength = mass[j].mean().item()
                spread = (weights[j].amax(-1)).mean().item()
                score = strength*spread*(max(0,r)**2)
                all_heads.append(dict(layer=i,head=j,mass=strength,peak=spread,
                                      correlation=r,score=score,position=c.tolist()))
        result[name] = dict(ids=txt, begin=begin,prefix=prefix,steps=len(inputs),dim=cfg.hidden_size,
                            heads=cfg.num_attention_heads,kv=cfg.num_key_value_heads,
                            phones=spikes(asr,wav,sr), ranked=sorted(all_heads,key=lambda h:-h['score'])[:25])
        (out/"timing.json").write_text(json.dumps(result,ensure_ascii=False))
    return {"lines":len(result)}
