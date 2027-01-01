"""Check which context aliases were actually emitted on evaluated WAVs."""
import json

import torch

from eval.eval_dev import save_wav
from experiments.m4_hg.build import check_name, digest
from experiments.m4_hg.evaluate import verified_weights
from experiments.m4_hg.features import observations
from experiments.m4_hg.trace import CACHE, capture, spikes
from experiments.m4_hg.worker import ROOT


@torch.inference_mode()
def main(backend,payload,out):
    name = check_name(payload["checkpoint"])
    run = ROOT/"runs"/check_name(payload.get("run",name))
    note = json.loads((ROOT/"runs"/name/"audit.json").read_text())["construction"]
    table = dict(zip(note["slots"],note["source"]))
    source = {r["id"]:r for r in map(json.loads,(run/"per_utterance.jsonl").read_text().splitlines())}
    obs = observations()
    folder = CACHE/out.name
    folder.mkdir(exist_ok=True,parents=True)
    result = {}
    with verified_weights(backend, name):
        for key in payload["ids"]:
            wave,sr,r,x = capture(backend._runner, source[key]["text"])
            path = out/"wavs"/(key+".wav")
            save_wav(path,wave,sr)
            if digest(path) != digest(run/"wavs"/path.name):
                raise ValueError("Trace differs from evaluation")
            torch.save(x.cpu(),folder/(key+".pt"))
            choices = [[j,c,table[c]] for j,c in enumerate(r["codes"]) if c in table]
            orig = obs[key]["codes"]
            history = [table.get(c,c) for c in r["codes"]]
            split = next((i for i,(a,b) in enumerate(zip(orig,history)) if a!=b),None)
            r.update(aliases=choices, history_divergence=split, history_identical=(orig==history),
                     phones=spikes(backend._build_asr_evaluator(),wave,sr))
            result[key] = r
    (out/"trace.json").write_text(json.dumps(result,ensure_ascii=False))
    return {"ids":list(result),"matches_audio":True}
