"""Evaluation-only local vowel checks using synced mono WAVs and the resident IPA CTC."""
import json
import math
import re
import statistics

import parselmouth
import torch

from eval.eval_dev import load_wav
from experiments.m4_hg.build import check_name
from experiments.m4_hg.trace import spikes
from experiments.m4_hg.worker import ROOT


def measure(track, t):
    def estimate(j):
        points = [track.get_value_at_time(j, t + d) for d in (-.005, 0., .005)]
        good = [f for f in points if math.isfinite(f)]
        return round(statistics.median(good)) if len(good) >= 2 else 0

    f1, f2 = estimate(1), estimate(2)
    return [f1, f2] if 210 < f1 < 1000 and 550 < f2 < 2850 else None


def describe(wave, sr, phones, anchor):
    # The anchor is a manually reviewed consonant spike, never a word predicted
    # by the language model. Keep both the time and phone window for auditing.
    onset, occurrence = anchor
    hits = [j for j, (_, ph) in enumerate(phones) if ph == onset]
    if len(hits) < occurrence:
        return {"usable": False, "reason": "no anchor"}
    j = hits[occurrence - 1] + 1
    if j + 1 >= len(phones):
        return {"usable": False, "reason": "truncated"}
    t, vowel = phones[j]
    row = {"context": phones[max(j-3,0):j+4], "vowel": vowel, "usable": False}
    if vowel[0] not in "aeiouɑɔɛæəɪʊʌɐɜɒɚ":
        return {**row, "reason": "no vowel"}
    start = .02*t + .0125
    stop = start + min(.070, .65 * .02 * (phones[j+1][0] - t))
    if stop - start < .025:
        return {**row, "reason": "short"}
    row.update(start=round(start, 4), stop=round(stop, 4))
    sound = parselmouth.Sound(wave, sampling_frequency=float(sr))
    for ceiling in (5000, 5500):
        track = sound.to_formant_burg(time_step=.005, maximum_formant=ceiling)
        frames = [measure(track, time) for time in (start, stop)]
        data = {"hz": frames, "bark": None}
        if all(frames):
            a, b = [[26.81*f/(1960+f)-.53 for f in frame] for frame in frames]
            data["bark"] = round(math.dist(a,b), 4)
        row[str(ceiling)] = data
    row["usable"] = all(row[k]["bark"] is not None for k in ("5000", "5500"))
    return row


@torch.inference_mode()
def main(backend, payload, out):
    asr = backend._build_asr_evaluator()
    result = {}
    for run in payload["runs"]:
        if run != "stage0_base":
            check_name(run)
        result[run] = {}
        for name, default in payload["anchors"].items():
            if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
                raise ValueError(name)
            path = ROOT / "runs" / run / "wavs" / (name + ".wav")
            wave, sr = load_wav(path)
            phones = spikes(asr, wave, sr)
            anchor = payload.get("overrides", {}).get(run, {}).get(name, default)
            result[run][name] = {"phones": phones, "duration": len(wave)/sr, "anchor": anchor,
                                  **describe(wave, sr, phones, anchor)}
    (out / "acoustics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return {"runs":list(result), "count":len(payload["anchors"])}
