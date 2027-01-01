"""Read native stop feature contributions through /ɾ/ + /p/ transitions."""
from collections import defaultdict
from contextlib import nullcontext
import json

import torch

from eval.eval_dev import save_wav
from experiments.m1.diagnose import verified_weights
from experiments.m1.specificity import LINES
from experiments.m1.trace import spikes

# The five signed coefficients and half dose correspond to the stop experiment.
FEATURES = ((22, 1113, 1.), (24, 2205, -1.), (25, 2257, -1.),
            (25, 1117, -1.), (25, 1627, -.5))
TEXT = {
    "tap": LINES["tap"],
    "p": "Her son put a cup of tea on the table.",
    "with": "Her daughter left a jug of water in the hall.",
    "forty": "Forty little birds scattered across the field.",
    "voiced": "They sell fresh vegetables beside the river.",
}


@torch.inference_mode()
def main(backend, payload, out):
    runner = backend._runner
    t3 = runner.model.t3
    asr = backend._build_asr_evaluator()
    folder = out / "wavs"
    folder.mkdir(exist_ok=True)
    results = {}
    checkpoint = payload.get("checkpoint")
    with verified_weights(backend, checkpoint) if checkpoint else nullcontext():
        for name, text in TEXT.items():
            data = defaultdict(list)

            def capture(layer):
                def read(_module, args, _output):
                    data[layer].append(args[0][0, -1].detach().clone())
                return read

            handles = []
            try:
                for layer in sorted({x[0] for x in FEATURES}):
                    proj = t3.tfmr.layers[layer].mlp.down_proj
                    handles.append(proj.register_forward_hook(capture(layer)))
                audio, sr, _ = runner.synthesize(text)
            finally:
                for handle in handles:
                    handle.remove()
            save_wav(folder / (name + ".wav"), audio, sr)
            n = round(25 * len(audio) / sr)
            assert all(len(x) == n + 1 for x in data.values())
            a = {layer: torch.stack(values[:n]) for layer, values in data.items()}
            signed = torch.stack([a[l][:, u] * w for l, u, w in FEATURES], dim=1)
            results[name] = {
                "text": text,
                "phones": spikes(asr, audio, sr),
                "signed": signed.float().cpu().tolist(),
                "transcript": asr.whisper_v3.transcribe(audio, sr, language="en", task="transcribe"),
            }
    vocab = asr.ctc_ipa.processor.tokenizer.get_vocab()
    targets = {p: vocab.get(p) for p in ("e", "eː", "ɛ", "eɪ", "o", "oː", "oʊ",
                                          "ɾ", "t", "ʈ", "d", "ɖ")}
    report = {"features": FEATURES, "vocabulary": targets, "lines": results}
    (out / "focus.json").write_text(json.dumps(report, ensure_ascii=False))
    return {"lines": len(results)}
