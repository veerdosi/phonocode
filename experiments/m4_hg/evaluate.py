"""Install audited checkpoint slices outside generation, then use the unmodified harness."""
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from experiments.m4_hg.build import CHECKPOINTS, changed, check_name, digest
from experiments.m4_hg.contexts import subset
from experiments.m4_hg.worker import ROOT


@contextmanager
def verified_weights(backend, checkpoint):
    # The stock model registers extra modules after its first generation. Copy
    # complete verified tensors by key and check for lossless dtype conversion.
    if backend.loaded_weights != "base" or backend._runner.active_weights != "base":
        raise RuntimeError("Expected base")
    if checkpoint == "base":
        yield
        return
    target = CHECKPOINTS / check_name(checkpoint)
    run = ROOT / "runs" / checkpoint
    report = json.loads((run / "constraints.json").read_text())
    audit = json.loads((run / "audit.json").read_text())
    if (not report["passed"] or Path(report["edited_dir"]) != target
            or changed(report) != audit["layers"]):
        raise ValueError("Checkpoint not verified")
    for f, expected in audit["sha256"].items():
        if digest(target / f) != expected:
            raise ValueError(f)
    runner = backend._runner
    originals = []
    try:
        with torch.no_grad():
            for layer in audit["layers"].values():
                f, key = layer["file"], layer["tensor_key"]
                mod = {"t3_cfg.safetensors": runner.model.t3, "s3gen.safetensors": runner.model.s3gen}[f]
                param = mod.state_dict()[key]
                with safe_open(str(backend.base_model_dir / f), framework="pt") as src:
                    base = src.get_tensor(key)
                if not torch.equal(param.cpu(), base):
                    raise ValueError(f"Resident tensor differs from frozen base in {key}")
                originals.append((param, base))
                with safe_open(str(target / f), framework="pt") as src:
                    tensor = src.get_tensor(key)
                if not torch.isfinite(tensor).all():
                    raise ValueError(key)
                param.copy_(tensor)
                if not torch.equal(param.cpu(), tensor):
                    raise ValueError(f"Lossy reload in {key}")
        runner.active_weights = str(target)
        backend._loaded_weights = str(target)
        yield
    finally:
        with torch.no_grad():
            for param, base in originals:
                param.copy_(base)
        runner.active_weights = "base"
        backend._loaded_weights = "base"


def main(backend, payload, out):
    group = payload.get("group", "dev")
    checkpoint = payload.get("checkpoint", out.name)
    prompts = subset(out, group, payload.get("ids", ()))
    options = {"output_dir": str(out)}
    if group != "full":
        options["prompts_path"] = str(prompts)
    if checkpoint != "base":
        base_id = f"m4_{group}_base" if group in ("screen", "unseen") else "stage0_base"
        ref = ROOT / "runs" / base_id
        for row in map(json.loads, prompts.read_text().splitlines()):
            if not (ref / "wavs" / (row["id"] + ".wav")).is_file():
                raise FileNotFoundError(row["id"])
        options.update(base_wav_dir=str(ref / "wavs"), baseline_metrics_path=str(ref / "metrics.json"))
    with verified_weights(backend, checkpoint):
        artifacts, metrics = backend.eval_dev(options)
    return {"artifacts": artifacts, "count": metrics["num_utterances"]}
