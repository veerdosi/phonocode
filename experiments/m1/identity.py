"""Reference distribution of same-speaker, different-text cosines, for interpretation only."""
import json
import numpy as np
from eval.eval_dev import load_wav
from eval.speaker_sim import ChatterboxVoiceEncoderEmbedder
from experiments.m1.worker import ROOT


def main(backend,payload,out):
    folder = ROOT/"runs"/"stage0_base"/"wavs"
    embed = ChatterboxVoiceEncoderEmbedder(backend._runner.model.ve)
    ids = [p["id"] for p in map(json.loads,open("data/dev_prompts.jsonl")) if p["id"].startswith(("M1","R0"))]
    x = np.stack([embed.embed(*load_wav(folder/(key+".wav"))) for key in ids])
    cosines = (x@x.T)[np.triu_indices(len(ids),1)]
    report = {"n":len(cosines),"ids":ids,"min":float(cosines.min()),"max":float(cosines.max()),
              "mean":float(cosines.mean()),"median":float(np.median(cosines))}
    (out/"identity.json").write_text(json.dumps(report,indent=1))
    return report
