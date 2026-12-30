"""Read-only, generation-time token microscope for phonetic minimal contrasts."""
import json
from collections import defaultdict

import torch
from eval.eval_dev import save_wav
from hpc.warm_worker import _resample_audio_16k
from safetensors import safe_open

LINES = {
    "weak": "Water, bottle, butter, better, pretty, forty, city, writing.",
    "strong": "Tea, tall, ten, top, attack, return, fourteen, retain.",
    "cluster": "Steam, stall, stem, stop, staying, still, store, state.",
    "face": "Take, train, late, paper, day, gate, rain, same.",
    "dress": "Tech, trend, let, pepper, debt, get, red, set.",
    "goat": "Open, local, road, home, code, coat, boat, stone.",
    "thought": "Often, caller, raw, hall, caught, court, bought, stall.",
    "quick": "We can take the train to the city for the day.",
    "paced": "We can take the train, to the city, for the day.",
}


def spikes(asr, audio, sr):
    ctc = asr.ctc_ipa
    x = ctc.processor(_resample_audio_16k(audio, sr), sampling_rate=16000, return_tensors="pt")
    z = ctc.model(**{k: v.to(ctc.device) for k,v in x.items()}).logits[0]
    ids = z.argmax(-1).tolist()
    tokens = ctc.processor.tokenizer.convert_ids_to_tokens(ids)
    return [[i, t] for i,t in enumerate(tokens)
            if ids[i] != ctc.model.config.pad_token_id and (not i or ids[i]!=ids[i-1])]


def logit_lens(t3, values, tokens):
    # Snapshot of the actual residual stream at each next-token decision.
    h = torch.stack([torch.cat(values[f"layer{i}"], 0) for i in range(30)])
    n = min(h.shape[1], len(tokens))
    h = h[:, :n]
    logits = t3.speech_head(t3.tfmr.norm(h)).float()
    y = torch.as_tensor(tokens[:n], device=h.device).view(1,n,1).expand(30,n,1)
    ll = logits.log_softmax(-1).gather(-1, y).squeeze(-1)
    return ll.T.cpu().numpy()


@torch.inference_mode()
def main(backend, payload, out):
    import numpy as np
    runner = backend._runner
    model = runner.model
    t3 = model.t3
    asr = backend._build_asr_evaluator()
    info = {}
    for name in ("t3", "s3gen"):
        mod = getattr(model, name)
        filename = "t3_cfg.safetensors" if name == "t3" else "s3gen.safetensors"
        with safe_open(str(backend.base_model_dir / filename), framework="pt") as f:
            base = set(f.keys())
            info[name] = {
                "shapes": {k: [f.get_slice(k).get_shape(), f.get_slice(k).get_dtype()]
                           for k in sorted(base) if "emb" in k or "head" in k or "cond" in k},
                "runtime_extra": sorted(set(mod.state_dict()) - base)[:8],
                "runtime_missing": sorted(base - set(mod.state_dict()))[:8],
            }
    (out/"architecture.json").write_text(json.dumps(info, indent=1))
    (out/"wavs").mkdir(exist_ok=True)
    results = {}
    cache = {}
    for name, text in payload.get("lines", LINES).items():
        values = defaultdict(list)
        handles = []

        def watch(module, key, mode):
            def capture(_module, args, output):
                if mode == "id":
                    x = args[0][0].reshape(-1)
                elif mode == "head":
                    x = args[0][0].reshape(-1, args[0].shape[-1])[-1:]
                else:
                    x = output[0] if isinstance(output, tuple) else output
                    x = x[0, -1:].reshape(1,-1)
                values[key].append(x.detach().clone())
            handles.append(module.register_forward_hook(capture))

        try:
            watch(t3.speech_emb, "speech", "id")
            watch(t3.text_emb, "text", "id")
            watch(t3.speech_head, "head", "head")
            for k,m in model.s3gen.named_modules():
                if isinstance(m,torch.nn.Embedding) and m.num_embeddings >= 6561:
                    watch(m, k, "id")
            for i, layer in enumerate(t3.tfmr.layers):
                watch(layer, f"layer{i}", "residual")
            audio, sr, _ = runner.synthesize(text)
        finally:
            for handle in handles:
                handle.remove()
        save_wav(out/"wavs"/(name+".wav"), audio, sr)
        record = {"text": text, "duration":len(audio)/sr, "phones": spikes(asr,audio,sr),
                  "shapes": {k:[len(v),list(v[0].shape)] for k,v in values.items() if not k.startswith("layer")}}
        for k,v in values.items():
            if not k.startswith("layer") and k!="head":
                record[k+"_ids"] = torch.cat(v).tolist()
        results[name] = record
        (out/"trace.json").write_text(json.dumps(results, ensure_ascii=False))
        # speech_emb first processes the built-in 150-token reference.
        # Only the tail actually sent to the acoustic decoder is generated.
        n = round(len(audio) * 25 / sr)
        tokens = record["flow.input_embedding_ids"][-n:]
        assert tokens == record["speech_ids"][-n:] and len(values["head"]) == n + 1
        record["tokens"] = tokens
        if tokens:
            cache[name+"_ll"] = logit_lens(t3, values, tokens)
            record["mean_logp"] = cache[name+"_ll"].mean(axis=0).tolist()
            residual = torch.cat(values["layer29"])
            h = torch.cat(values["head"])
            record["max_lens_error"] = (t3.tfmr.norm(residual)-h).abs().max().item()
            cache[name+"_head"] = torch.cat(values["head"]).float().cpu().numpy()
        print(name,record["shapes"],len(tokens),flush=True)
    (out/"trace.json").write_text(json.dumps(results, ensure_ascii=False))
    np.savez_compressed(out/"lens.npz", **cache)
    return {"utterances":len(results)}
