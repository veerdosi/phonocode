"""Inspect release spectra and closure energy near decoded coronals.

The CTC peaks are approximate. This diagnostic does not infer tongue position
from a burst and it keeps unvoiced, unreleased and substituted items visible.
"""
import json
import math
import re

import numpy as np
import parselmouth
from scipy.signal import stft
import torch

from eval.eval_dev import load_wav
from experiments.m1.trace import spikes
from experiments.m1.word_motion import align
from experiments.m1.worker import ROOT

MARKERS = {"t","d","ɾ","ʈ","ɖ","tʃ","tʰ","ʈʰ"}
LANDMARKS = {
    "M1_02": ["right"],"M1_03":["updated"],"M1_04":["forty"],
    "M1_07":["robotics"],"M1_08":["water","bottle"],
    "M1_09":["Saturday","crowded"],"M1_10":["let","quarterly"],
    "R0_02":["heading","security"],"R0_03":["autumn","scattered"],
    "R0_04":["calibrated","recorded"],
}


def inspect(wav,sr,ids,phones,targets):
    hop = round(.002*sr)
    win = round(.010*sr)
    f,t,z = stft(wav,fs=sr,nperseg=win,noverlap=win-hop)
    power = np.abs(z)**2
    mask = (f>=1500)&(f<=7500)
    band = power[mask]
    energy = power.sum(0)
    high = band.sum(0)
    voice = power[(f>=80)&(f<1000)].sum(0)
    flux = np.maximum(np.diff(band**.5,axis=1,prepend=0),0).sum(0)
    path = parselmouth.Sound(wav,sampling_frequency=sr).to_formant_burg(time_step=.005,maximum_formant=5000)
    def db(x):
        return 10*np.log10(x+1e-12)
    def region(time,lo,hi):
        return np.flatnonzero((t>=time+lo)&(t<time+hi))
    rows = []
    for word,j in targets:
        row = {"word":word,"phone":None,"release":False}
        rows.append(row)
        if j is None:
            continue
        frame,p = phones[j]
        row.update(phone=p,context="".join(q for _,q in phones[max(0,j-2):j+3]))
        if p not in MARKERS:
            continue
        center = .02*frame+.0125
        ix = region(center,-.028,.038)
        if not len(ix):
            continue
        r = ix[np.argmax(flux[ix])]
        check = region(t[r],-.003,.007)
        early = region(t[r],-.038,-.005)
        late = region(t[r],.008,.088)
        if not len(early) or not len(late):
            continue
        spectrum = band[:,check].mean(1)
        centroid = np.dot(spectrum,f[mask])/(spectrum.sum()+1e-12)
        delta = db(high[check].mean())-db(np.percentile(high[early],30))
        closure = db(np.max(energy[late]))-db(np.percentile(energy[early],30))
        row.update(release=bool(delta>=9 and closure>=10),peak=frame,
                   peak_code=ids[frame//2] if ids else None,burst_ms=round(t[r]*1000),
                   burst_code=ids[min(len(ids)-1,int(t[r]*25))] if ids else None,
                   centroid_hz=round(centroid),flux_db=round(float(delta),1),
                   dip_db=round(float(closure),1))
        # The return of voicing-band energy is an approximate lag, not a
        # direct measurement of glottal onset. Coda silence is left missing.
        voiced = late[(voice[late]>.2*np.max(voice[late])) & (voice[late]>.02*np.max(voice))]
        if len(voiced):
            k = voiced[0]
            row["lag_ms"] = round((t[k]-t[r])*1000)
            gaps = []
            for d in (.005,.010,.015,.020):
                f2,f3 = (path.get_value_at_time(j,t[k]+d) for j in (2,3))
                if math.isfinite(f2) and math.isfinite(f3) and 550<f2<2700 and 1750<f3<3750:
                    gaps.append(f3-f2)
            if gaps:
                row["f3_f2_hz"] = round(np.median(gaps))
    return rows


@torch.inference_mode()
def main(backend,payload,out):
    results = {}
    if payload.get("runs"):
        asr = backend._build_asr_evaluator()
        for key in payload.get("ids",list(LANDMARKS)):
            assert key in LANDMARKS
            for name in ["stage0_base",*payload["runs"]]:
                if not re.fullmatch("m1_[a-z0-9_]+|stage0_base",name):
                    raise ValueError(name)
                wav,sr = load_wav(ROOT/"runs"/name/"wavs"/(key+".wav"))
                phones = spikes(asr,wav,sr)
                if name=="stage0_base":
                    base = phones
                    taps = [i for i,(_,p) in enumerate(phones) if p=="ɾ"]
                    ref = list(zip(LANDMARKS[key],taps,strict=True))
                pairs = align(base,phones)
                targets = [(w,pairs.get(j)) for w,j in ref]
                results.setdefault(name,{})[key] = inspect(wav,sr,None,phones,targets)
    else:
        for folder in ("m1_trace_aligned","m1_vowels","m1_coronals"):
            root = ROOT/"runs"/folder
            for k,row in json.loads((root/"trace.json").read_text()).items():
                if folder!="m1_coronals" and k not in ("weak","link","strong","cluster","clear"):
                    continue
                targets = [(str(i),i) for i,(_,p) in enumerate(row["phones"]) if p in MARKERS]
                wav,sr = load_wav(root/"wavs"/(k+".wav"))
                results[k] = inspect(wav,sr,row["tokens"],row["phones"],targets)
    (out/"bursts.json").write_text(json.dumps(results,ensure_ascii=False,indent=1))
    return {"groups":len(results)}
