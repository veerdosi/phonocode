"""Secondary vowel check on WAVs. Never supply any measurement to generation.

Use the original phone spikes to identify the named nuclei. Compare the same
words via a global phone alignment, including missing or substituted vowels
explicitly. These are approximate landmarks, not forced vowel boundaries.
"""
import json
import math
import re
import statistics
import torch
import parselmouth

from eval.eval_dev import load_wav
from experiments.m1.trace import spikes
from experiments.m1.worker import ROOT

FACE = {"eɪ","e","eː"}
GOAT = {"oʊ","oː","o","əʊ"}
# Ordinals in the frozen CTC e/o sequence, including ignored vowels in
# e.g. morning, before, forty, store and porch, which are not GOAT words.
NUCLEI = {
    "M1_01": "- take open -", "M1_02": "taking metro", "M1_03": "updated - today",
    "M1_04": "train -", "M1_06": "wait gate -", "M1_07": "fellowship",
    "M1_09": "Saturday - local", "M1_10": "- over samosas",
    "R0_01": "neighborhood stays open Thursday", "R0_02": "gate - -",
    "R0_03": "maple -", "R0_04": "calibrated - baseline", "R0_05": "trail - lake",
    "R0_06": "bakery sourdough loaves",
}


def align(base, current):
    """Return indices of corresponding decoded phones. Allow gaps in either arm."""
    n,m = len(base),len(current)
    grid = [[(i+j,0) for j in range(m+1)] for i in range(n+1)]
    for i,(_,p) in enumerate(base,1):
        for j,(_,q) in enumerate(current,1):
            family = any(p in group and q in group for group in (FACE,GOAT))
            cost = 0 if p==q else .25 if family else 1
            grid[i][j] = min((grid[i-1][j-1][0]+cost,0),
                             (grid[i-1][j][0]+1,1),(grid[i][j-1][0]+1,2))
    pairs = {}
    while n and m:
        step = grid[n][m][1]
        if not step:
            pairs[n-1] = m-1
        n -= step != 2
        m -= step != 1
    return pairs


def measure(track, start, stop):
    def estimate(j,t):
        hz = [track.get_value_at_time(j,t+d) for d in (-.005,0,.005)]
        good = [f for f in hz if math.isfinite(f)]
        return round(statistics.median(good)) if len(good)>=2 else 0
    def bark(f):
        return 26.81*f/(1960+f)-.53
    early,late = [[estimate(j,t) for j in (1,2)] for t in (start,stop)]
    if any(not (210 < f1 < 950 and 550 < f2 < 2850) for f1,f2 in (early,late)):
        return None
    return {"early":early,"late":late,"movement_bark":round(math.dist(
        [bark(f) for f in early],[bark(f) for f in late]),4)}


@torch.inference_mode()
def main(backend,payload,out):
    asr = backend._build_asr_evaluator()
    results = []
    for key in payload.get("ids",list(NUCLEI)):
        assert key in NUCLEI
        for name in ["stage0_base",*payload["runs"]]:
            if not re.fullmatch("m1_[a-z0-9_]+|stage0_base",name):
                raise ValueError(name)
            wav,sr = load_wav(ROOT/"runs"/name/"wavs"/(key+".wav"))
            phones = spikes(asr,wav,sr)
            if name=="stage0_base":
                base = phones
                candidates = [i for i,(_,p) in enumerate(base) if p in FACE|GOAT]
                targets = dict(zip(candidates,NUCLEI[key].split(),strict=True))
            pairs = align(base,phones)
            sound = parselmouth.Sound(wav,sampling_frequency=float(sr))
            tracks = {k:sound.to_formant_burg(time_step=.005,maximum_formant=k)
                      for k in (5000,5500)}
            for i,word in targets.items():
                if word=="-":
                    continue
                family = FACE if base[i][1] in FACE else GOAT
                row = {"run":name,"id":key,"word":word,"family":"FACE" if family==FACE else "GOAT",
                       "phone":None,"usable":False}
                results.append(row)
                if i not in pairs:
                    continue
                j = pairs[i]
                frame,p = phones[j]
                row["phone"] = p
                row["context"] = "".join(q for _,q in phones[max(0,j-2):j+3])
                if p not in family:
                    continue
                # 50 Hz CTC peak plus half the analysis window. Avoid the
                # next consonant and long word-final tails. No extrapolation.
                start = .02*frame+.0125
                gap = .02*(phones[j+1][0]-frame) if j+1<len(phones) else len(wav)/sr-start
                stop = start+min(.070,.65*gap)
                row.update(start=round(start,4),stop=round(stop,4))
                if stop-start<.025:
                    continue
                for ceiling,track in tracks.items():
                    row[str(ceiling)] = measure(track,start,stop)
                row["usable"] = all(row[str(k)] for k in tracks)
    (out/"motion.json").write_text(json.dumps(results,ensure_ascii=False,indent=1))
    return {"rows":len(results),"usable":sum(r["usable"] for r in results)}
