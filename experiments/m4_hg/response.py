"""Check the actual generation trajectory of an already verified checkpoint.

Run separately from eval. Require PCM equality to the uninstrumented run.
"""
import json

import torch

from eval.eval_dev import save_wav
from experiments.m4_hg.build import check_name, digest
from experiments.m4_hg.evaluate import verified_weights
from experiments.m4_hg.features import observations, replay
from experiments.m4_hg.trace import CACHE, capture, spikes
from experiments.m4_hg.worker import ROOT


@torch.inference_mode()
def main(backend, payload, out):
    name = check_name(payload["checkpoint"])
    source = ROOT / "runs" / check_name(payload.get("run", name))
    audit = json.loads((ROOT / "runs" / name / "audit.json").read_text())
    meta = audit["construction"]
    layer = meta["layer"]
    runner = backend._runner
    t3 = runner.model.t3
    asr = backend._build_asr_evaluator()
    obs = observations()
    ref = {r["id"]: r for r in map(json.loads,(source / "per_utterance.jsonl").read_text().splitlines())}
    results = {}
    folder = CACHE / out.name
    folder.mkdir(exist_ok=True, parents=True)
    with verified_weights(backend, name):
        for key in payload["ids"]:
            record = ref[key]
            wave, sr, row, x = capture(runner, record["text"])
            path = out / "wavs" / (key + ".wav")
            save_wav(path, wave, sr)
            if digest(source / "wavs" / path.name) != digest(path):
                raise RuntimeError(f"Trace changed audio for {key}")
            torch.save(x.cpu(), folder / (key + ".pt"))
            row["phones"] = spikes(asr,wave,sr)
            if "head" in meta:
                idx = 64 * meta["head"] + meta["value"]
                read = replay(t3, x, [layer], "attn")[0][layer]
                proj = t3.tfmr.layers[layer].self_attn.o_proj
                signal = read[...,idx] * proj.weight[:,idx].norm()
            else:
                idx = meta["units"]
                mlp = t3.tfmr.layers[layer].mlp
                raw = replay(t3, x, [layer])[0][layer]
                values = mlp.act_fn(mlp.gate_proj(raw)[...,idx]) * mlp.up_proj(raw)[...,idx]
                signal = (values @ mlp.down_proj.weight[:,idx].T).norm(dim=-1)
            row["amplitude"] = [[round(y,3) for y in z] for z in signal[:,row["first"]:].tolist()]
            if key in obs:
                row["divergence"] = next((i for i,(a,b) in enumerate(zip(row["codes"],obs[key]["codes"]))
                                           if a!=b),None)
            results[key] = row
    (out / "trace.json").write_text(json.dumps(results, ensure_ascii=False))
    return {"ids":list(results), "matches_audio":True}
