"""Evaluate verified deltas on a resident base. Restore changed tensors even on error."""
import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from experiments.m1.worker import ROOT

BASE_RUN = ROOT/"runs"/"stage0_base"


@contextmanager
def verified_weights(backend, checkpoint):
    if not re.fullmatch(r"m1_[a-z0-9_]+", checkpoint):
        raise ValueError(checkpoint)
    if backend.loaded_weights != "base":
        raise ValueError("Start from the frozen base")
    target = ROOT/"checkpoints"/checkpoint
    run = ROOT/"runs"/checkpoint
    report = json.loads((run/"constraints.json").read_text())
    audit = json.loads((run/"audit.json").read_text())
    if not report["passed"] or Path(report["edited_dir"]) != target:
        raise ValueError("Checkpoint not verified")
    runner = backend._runner
    originals = []
    previous = runner.active_weights
    try:
        # Chatterbox can register additional inference modules after generation.
        # Copy only the verified parameters directly from the checked files.
        with torch.no_grad():
            for layer in audit["layers"].values():
                f, key = layer["file"], layer["tensor_key"]
                mod = {"t3_cfg.safetensors":runner.model.t3, "s3gen.safetensors":runner.model.s3gen}[f]
                param = mod.state_dict()[key]
                with safe_open(str(backend.base_model_dir/f), framework="pt") as src:
                    base = src.get_tensor(key)
                if not torch.equal(param.cpu(), base.to(param.dtype)):
                    raise ValueError(f"Resident tensor differs from frozen base in {key}")
                originals.append((param, base))
                with safe_open(str(target/f), framework="pt") as src:
                    tensor = src.get_tensor(key)
                if not torch.isfinite(tensor).all():
                    raise ValueError(key)
                param.copy_(tensor)
                if not torch.equal(param.cpu(),tensor):
                    raise ValueError(f"Lossy reload in {key}")
        runner.active_weights = str(target)
        backend._loaded_weights = str(target)
        yield
    finally:
        with torch.no_grad():
            for param, base in originals:
                param.copy_(base)
        runner.active_weights = previous
        backend._loaded_weights = "base"


def main(backend, payload, out):
    checkpoint = payload.get("checkpoint",out.name)
    options = dict(output_dir=str(out), base_wav_dir=str(BASE_RUN/"wavs"),
                   baseline_metrics_path=str(BASE_RUN/"metrics.json"))
    if "ids" in payload:
        ids = set(payload["ids"])
        lines = Path("data/dev_prompts.jsonl").read_text().splitlines()
        selected = [line for line in lines if json.loads(line)["id"] in ids]
        if len(selected) != len(ids):
            raise ValueError(ids)
        subset = out/"subset.jsonl"
        subset.write_text("\n".join(selected)+"\n")
        options["prompts_path"] = str(subset)
    with verified_weights(backend, checkpoint):
        artifacts, metrics = backend.eval_dev(options)
    return {"artifacts":artifacts, "count":metrics["num_utterances"]}
