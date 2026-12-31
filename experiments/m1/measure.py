"""Contextual acoustic checks. No recognizer feedback is used for generation."""
import json
from pathlib import Path
import re
import numpy as np
import torch
from scipy.signal import resample_poly
from eval.eval_dev import load_wav
from eval.psp_diagnostics import _lpc_formants_hz
from experiments.m1.trace import spikes
from experiments.m1.worker import ROOT


def formants(x, time):
    i = round(10000*time)
    frame = x[max(0,i-160):i+160]
    f = _lpc_formants_hz(frame,10000,12)
    if len(f)<2 or not (260 < f[0] < 950 and 650 < f[1] < 2800):
        return None
    return [round(f[0]),round(f[1])]


@torch.inference_mode()
def main(backend,payload,out):
    asr = backend._build_asr_evaluator()
    results = {}
    for name in payload["runs"]:
        if not re.fullmatch("m1_[a-z0-9_]+|stage0_base",name):
            raise ValueError(name)
        folder = ROOT/"runs"/name/"wavs"
        results[name] = {}
        for key in payload["ids"]:
            if not re.fullmatch("(M1|R0)_[0-9]{2}",key):
                raise ValueError(key)
            wav,sr = load_wav(folder/(key+".wav"))
            phones = spikes(asr,wav,sr)
            x = resample_poly(wav,10000,sr)
            measurements = []
            for i,(frame,p) in enumerate(phones):
                if p not in ("eɪ","oʊ","e","eː","o","oː","ɛ","əʊ"):
                    continue
                t = frame*.02+.0125
                # Approximate local early/late frames, avoiding the next spike.
                end = min(t+.06,phones[i+1][0]*.02-.0125) if i+1<len(phones) else t+.06
                if end-t < .025:
                    continue
                measurements.append(dict(phone=p, t=t, end=end,
                                         context="".join(q for _,q in phones[max(0,i-3):i+4]),
                                         early=formants(x,t), late=formants(x,end)))
            results[name][key] = {"spikes":phones,"vowels":measurements}
    (out/"measurements.json").write_text(json.dumps(results,ensure_ascii=False))
    return {"runs":len(results)}
