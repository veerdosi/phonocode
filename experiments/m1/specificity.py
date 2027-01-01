"""Measure the existing isolated-vowel keys on new short contrasts.

Only read hooks on normal synthesis. The same script can check a verified
checkpoint. No response is added to or subtracted from the model.
"""
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from eval.eval_dev import load_wav, save_wav
from experiments.m1.diagnose import verified_weights
from experiments.m1.selectivity import channel
from experiments.m1.trace import spikes
from experiments.m1.worker import ROOT

LINES = {
    "near": "Deer, ear, fear, hear, gear, year, clear, near.",
    "high": "Please leave three clean sheets by the green screen.",
    "tap": "Her daughter put a bottle of water on the table.",
    "front": "Dave came late and asked Kate to wait at the main gate.",
    "back": "Joe drove home alone on the old coastal road.",
    "other": "We moved the blue stool to the far side of the room.",
}


@torch.inference_mode()
def main(backend,payload,out):
    if payload.get("rescore"):
        decoder = backend._build_asr_evaluator().whisper_v3
        records = {}
        for source in payload["rescore"]:
            if not re.fullmatch(r"m1_specificity(?:_[a-z0-9_]+)?",source):
                raise ValueError(source)
            path = ROOT/"runs"/source
            data = json.loads((path/"specificity.json").read_text())
            scored = {}
            for name,text in LINES.items():
                assert data[name]["text"]==text
                audio,sr = load_wav(path/"wavs"/(name+".wav"))
                scored[name] = decoder.transcribe(audio,sr,language="en",task="transcribe")
            records[source] = scored
        (out/"transcripts.json").write_text(json.dumps(records,indent=2))
        return {"rescored":len(records)}
    runner = backend._runner
    keys = json.loads(Path("experiments/m1/vowel_keys.json").read_text())
    targets = {tag:int(tag.split("_")[1]) for tag in keys}
    asr = backend._build_asr_evaluator()
    summary = {}
    folder = out/"wavs"
    folder.mkdir(exist_ok=True)
    check = verified_weights(backend,payload["checkpoint"]) if payload.get("checkpoint") else nullcontext()
    with check:
        for name,line in LINES.items():
            collected = defaultdict(list)
            def watch(layer):
                def capture(mod,args,result):
                    collected[layer].append(args[0][0,-1].detach().clone())
                return capture
            handles = [runner.model.t3.tfmr.layers[i].mlp.gate_proj.register_forward_hook(watch(i))
                       for i in sorted(set(targets.values()))]
            try:
                audio, sr, _ = runner.synthesize(line)
            finally:
                for handle in handles:
                    handle.remove()
            save_wav(folder/(name+".wav"),audio,sr)
            phones = spikes(asr,audio,sr)
            response = {}
            n = round(len(audio)*25/sr)
            for tag,layer in targets.items():
                x = torch.stack(collected[layer]).cpu().float()
                assert len(x)==n+1
                x = x[:n]
                k,c = (torch.tensor(keys[tag][field]) for field in ("contrast","common"))
                modes = {}
                for slope,threshold in [(7.,.40),(30.,.45),(36.,.52)]:
                    gate,up = channel(k,c,threshold,slope,.5)
                    v = F.silu(x@gate)*(x@up)
                    modes[str(int(slope))] = [round(float(y),5) for y in v]
                response[tag] = modes
            summary[name] = {"text":line,"phones":phones,"response":response}
    (out/"specificity.json").write_text(json.dumps(summary, ensure_ascii=False))
    return {"lines":len(summary)}
