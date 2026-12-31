"""Read voiced pitch spans and terminal movement on existing English WAVs."""
import json
import re

import numpy as np
import parselmouth

from experiments.m1.worker import ROOT


def measure(path):
    sound = parselmouth.Sound(str(path))
    # Conservative adult speech bounds, identical across prompts and arms.
    pitch = sound.to_pitch_ac(time_step=.01, pitch_floor=70, pitch_ceiling=350)
    frequency = pitch.selected_array["frequency"]
    voiced = frequency[frequency > 0]
    if len(voiced) < 30:
        return None
    semitones = 12 * np.log2(voiced / np.median(voiced))
    q10, q90 = np.percentile(semitones, [10, 90])
    # Two 100 ms windows of voiced frames with a 100 ms separation.
    ending = np.median(semitones[-10:]) - np.median(semitones[-30:-20])
    return {
        "median_hz":round(float(np.median(voiced)), 3),
        "span_st":round(float(q90 - q10), 3),
        "end_st":round(float(ending), 3),
        "voiced_fraction":round(len(voiced)/len(frequency), 4),
        "duration_s":round(sound.duration, 5),
    }


def main(backend, payload, out):
    rows = {}
    for name in ["stage0_base",*payload["runs"]]:
        if not re.fullmatch(r"stage0_base|m1_[a-z0-9_]+",name):
            raise ValueError(name)
        root = ROOT/"runs"/name/"wavs"
        examples = {}
        for key in [f"M1_{i:02}" for i in range(1,11)] + [f"R0_{i:02}" for i in range(1,7)]:
            path = root / (key+".wav")
            examples[key] = measure(path)
        rows[name] = examples
    (out/"prosody.json").write_text(json.dumps(rows,indent=1))
    return {"runs":len(rows)}
