"""Inspect central 32 ms of each generated 40 ms unit, using LPC only as a cross-check."""
import json
from scipy.signal import resample_poly
import numpy as np
from eval.eval_dev import load_wav
from eval.psp_diagnostics import _lpc_formants_hz
from experiments.m1.worker import ROOT


def trajectory(x, sr):
    wav = resample_poly(x, 10000, sr)
    result = []
    for i in range(0,len(wav)-399,400):
        y = wav[i+40:i+360]
        f = _lpc_formants_hz(y,10000,12)
        result.append([int(round(20*np.log10(np.mean(y**2)**.5+1e-9))),*[int(v) for v in f[:3]]])
    return result


def main(backend, payload, out):
    results = {}
    for name in ("m1_trace_aligned","m1_vowels"):
        root = ROOT/"runs"/name
        for key,row in json.loads((root/"trace.json").read_text()).items():
            frames = trajectory(*load_wav(root/"wavs"/(key+".wav")))
            results[key] = [[code,*v] for code,v in zip(row["tokens"],frames)]
    (out/"trajectory.json").write_text(json.dumps(results))
    return {"lines":len(results)}
