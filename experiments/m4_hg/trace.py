"""Read-only native T3 trace. All cached model activations stay on scratch.

Adapted from the M1 timing + trace diagnostics, with separate conditional
and unconditional frames, explicit vocabulary labels and a code suffix check.
"""
import json

import torch
from tokenizers import Tokenizer

from eval.eval_dev import save_wav
from experiments.m4_hg.contexts import DEV, rows
from experiments.m4_hg.worker import ROOT
from hpc.warm_worker import _resample_audio_16k

CACHE = ROOT / "worker" / "m4_hg_cache"
TRACKERS = [(6, 9), (9, 2), (12, 15), (13, 11), (14, 12)]
ANCHORS = {
    "face": "Please say main again.",
    "price": "Please say mine again.",
    "dress": "Please say men again.",
    "open": "Please say meh again.",
    "front": "Many men went home.",
    "nasal": "Ten men came in.",
    "negative": "Rain on the plain fell mainly at night.",
    "h1": "Agar main abhi niklun toh?",
    "h2": "Toh main kya karun?",
    "h3": "Phir main bazaar jaunga.",
    "e1": "Mujhe main file de do.",
    "e2": "Iska main reason kya hai?",
    "e3": "Phir main menu kholo.",
    "eng": "We took the main path.",
    "decoy": "A man said mine, then came back.",
    "word": "They say meh in reply.",
    "end": "Meh, that seems fair.",
    "h4": "Ab main kahan jaaun?",
    "h5": "Toh main bhi chalta hoon.",
    "h6": "Kal se main kaam shuru karunga.",
    "e4": "Take the main road home.",
    "e5": "Put mine on the shelf.",
}


def spikes(asr, audio, sr):
    ctc = asr.ctc_ipa
    x = ctc.processor(_resample_audio_16k(audio, sr), sampling_rate=16000, return_tensors="pt")
    z = ctc.model(**{k: v.to(ctc.device) for k, v in x.items()}).logits[0]
    ids = z.argmax(-1).tolist()
    tokens = ctc.processor.tokenizer.convert_ids_to_tokens(ids)
    return [[i, t] for i, t in enumerate(tokens)
            if ids[i] != ctc.model.config.pad_token_id and (not i or ids[i] != ids[i-1])]


@torch.inference_mode()
def capture(runner, text):
    model = runner.model
    t3 = model.t3
    inputs, text_ids, speech_ids, flow_ids, handles = [], [], [], [], []

    def read(_mod, args, kwargs):
        inputs.append(kwargs["inputs_embeds"].detach().clone())

    def ids(buf):
        def read_id(_mod, args, _out):
            buf.append(args[0][0].detach().clone().flatten())
        return read_id

    try:
        handles.append(t3.tfmr.register_forward_pre_hook(read, with_kwargs=True))
        handles.append(t3.text_emb.register_forward_hook(ids(text_ids)))
        handles.append(t3.speech_emb.register_forward_hook(ids(speech_ids)))
        handles.append(model.s3gen.flow.input_embedding.register_forward_hook(ids(flow_ids)))
        wave, sr, _ = runner.synthesize(text)
    finally:
        for handle in handles:
            handle.remove()
    n = round(len(wave) * 25 / sr)
    token = torch.cat(flow_ids)[-n:]
    assert torch.equal(token, torch.cat(speech_ids)[-n:]) and len(inputs) == n + 1
    first = inputs[0].shape[1] - 1
    record = dict(text=text, ids=text_ids[0].tolist(), begin=first-len(text_ids[0]),
                  first=first, codes=token.tolist())
    return wave, sr, record, torch.cat(inputs, dim=1)


@torch.inference_mode()
def main(backend, payload, out):
    runner = backend._runner
    t3 = runner.model.t3
    enc = Tokenizer.from_file(str(backend.base_model_dir / "tokenizer.json"))
    asr = backend._build_asr_evaluator()
    examples = {r["id"]: r["text"] for r in map(json.loads, DEV.read_text().splitlines())}
    examples.update({row["id"]: row["text"] for row in rows("screen")})
    examples.update(ANCHORS)
    cache = CACHE / out.name
    cache.mkdir(parents=True, exist_ok=True)
    observations = {}
    for name in payload["lines"]:
        wave, sr, r, x = capture(runner, examples[name])
        save_wav(out / "wavs" / (name + ".wav"), wave, sr)
        torch.save(x.cpu(), cache / (name + ".pt"))
        r["phones"] = spikes(asr, wave, sr)
        r["bpe"] = [enc.id_to_token(i) for i in r["ids"]]
        first, begin = r["first"], r["begin"]
        y = t3.tfmr(inputs_embeds=x[:1], output_attentions=True, use_cache=False)
        r["attention"] = {}
        for i, j in TRACKERS:
            a = y.attentions[i][0, j, first:, begin:first].float()
            strength, pos = a.max(dim=-1)
            r["attention"][f"{i}.{j}"] = [[idx, round(score, 3)] for idx, score in
                                        zip(pos.tolist(), strength.tolist())]
        r["shape"] = list(x.shape)
        observations[name] = r
        (out / "trace.json").write_text(json.dumps(observations, ensure_ascii=False))
        del y
    return {"lines": list(observations)}
