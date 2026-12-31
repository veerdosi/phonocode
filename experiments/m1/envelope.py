"""Independent spectral check for the same predeclared vowel landmarks.

A smoothed, level-normalized envelope avoids choosing an LPC ceiling. A
voiced-window check guards against measuring consonant or silence transitions.
This diagnostic reads completed WAVs and never feeds back into synthesis.
"""
import json
import re

import numpy as np

from eval.eval_dev import load_wav
from experiments.m1.worker import ROOT


def window(audio,sr,time):
    half = round(.020*sr)
    center = round(time*sr)
    if center < half or center + half > len(audio):
        return None
    x = audio[center-half:center+half].astype(np.float64)
    x -= x.mean()
    rms = np.mean(x*x)**.5
    if rms < 1.e-3:
        return None
    x /= rms
    # Normalized autocorrelation over adult speech pitch periods.
    lag = np.arange(round(sr/350),round(sr/70)+1)
    corr = np.correlate(x,x,mode="full")[len(x)-1+lag]
    power = np.concatenate(([0.], np.cumsum(x*x)))
    norm = np.sqrt(power[len(x)-lag]*(power[-1]-power[lag]))
    periodicity = float(np.max(corr/np.maximum(norm,1.e-10)))
    nfft = 2048
    hz = np.fft.rfftfreq(nfft,1/sr)
    spectrum = np.abs(np.fft.rfft(x*np.hanning(len(x)),n=nfft))**2
    b = 26.81*hz/(1960+hz)-.53
    # One-Bark standard deviation. Span covers the broad F1 and F2 bands.
    bands = np.exp(-.5*(b[None,:]-np.arange(2.5,16.1,.5)[:,None])**2)
    bands[:,(hz<150)|(hz>3650)] = 0.
    db = 10*np.log10((bands/bands.sum(1,keepdims=True))@spectrum+1.e-10)
    return periodicity,db-db.mean()


def summarize(audio,sr,row):
    if "stop" not in row or row["stop"]-row["start"]<.025:
        return None
    values = [window(audio,sr,row[k]) for k in ("start","stop")]
    if any(v is None for v in values):
        return None
    (a,early),(b,late) = values
    return {"minimum_periodicity":round(min(a,b),4),"voiced":min(a,b)>=.35,
            "change_db":round(float(np.mean((late-early)**2)**.5),4)}


def main(backend,payload,out):
    src = payload.get("source",out.name)
    if not re.fullmatch("m1_[a-z0-9_]+",src):
        raise ValueError(src)
    source = json.loads((ROOT/"runs"/src/"motion.json").read_text())
    cache = {}
    results = []
    for row in source:
        run, key = row["run"],row["id"]
        if not re.fullmatch(r"m1_[a-z0-9_]+|stage0_base",run) or not re.fullmatch(r"(M1|R0)_\d\d",key):
            raise ValueError((run,key))
        if (run,key) not in cache:
            cache[run,key] = load_wav(ROOT/"runs"/run/"wavs"/(key+".wav"))
        x,sr = cache[run,key]
        item = {k:row[k] for k in ("id","run","word","family","phone")}
        item["measurement"] = summarize(x,sr,row)
        results.append(item)
    (out/"envelope.json").write_text(json.dumps(results,ensure_ascii=False,indent=1))
    return {"total":len(results),"voiced":sum(bool(r["measurement"] and r["measurement"]["voiced"]) for r in results)}
