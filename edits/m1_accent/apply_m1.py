"""Rebuild the M1 checkpoint from frozen monolingual Chatterbox on CPU.

Only the T3 value columns listed below change. The readout and final RMSNorm
supply the direction, unmodified. No training data, speech or inference model
is needed to apply the transform.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE = Path("/home/users/ntu/veer001/phonocode_frozen/chatterbox_base")
UNCHANGED = ("s3gen.safetensors", "ve.safetensors", "tokenizer.json", "conds.pt")

# 25 Hz speech units at the aligned tap events in water, bottle, butter,
# better, pretty, forty, city and writing. See experiments/m1/anchors.json.
TAPS = (945, 189, 109, 216, 223, 946, 139, 141)
# Unaspirated /t/ following /s/. The first six anchors come from the
# "Steam, stall, stem..." list. Still, stem, stall and stick on the paired
# short-lag line supply three additional distinct codes (coronals.json).
STOPS = (303, 1275, 1032, 60, 2490, 789, 2247, 3462, 2733)

# Layer, SwiGLU feature index and signed gain. The sign follows that feature's
# activation on taps. Unit 1627 receives half gain due to its earlier response.
COLUMNS = ((22, 1113, 10.0), (24, 2205, -10.0), (25, 2257, -10.0),
           (25, 1117, -10.0), (25, 1627, -5.0))


@torch.no_grad()
def transform(tensors):
    """Return a new mapping. Clone only edited tensors to preserve the source."""
    head = tensors["speech_head.weight"]
    scale = tensors["tfmr.norm.weight"]
    if head.shape != (8194, 1024) or scale.shape != (1024,) or head.dtype != torch.float32:
        raise ValueError("Expected the frozen English T3 readout and RMSNorm")
    contrast = head[list(STOPS)].mean(0) - head[list(TAPS)].mean(0)
    axis = contrast * scale
    length = axis.norm()
    if not torch.isfinite(length) or length == 0:
        raise ValueError("Invalid stop versus tap direction")
    axis /= length
    result = dict(tensors)
    for layer, feature, gain in COLUMNS:
        key = f"tfmr.layers.{layer}.mlp.down_proj.weight"
        if result[key] is tensors[key]:
            result[key] = tensors[key].clone()
        result[key][:, feature] += gain * axis
    return result


def apply(base: Path, output: Path):
    base, output = base.resolve(strict=True), output.resolve()
    if output == base or base in output.parents or "phonocode_frozen" in output.parts:
        raise ValueError("Choose a fresh checkpoint directory outside the frozen tree")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".m1-") as tmp:
        staging = Path(tmp)
        for name in UNCHANGED:
            shutil.copyfile(base / name, staging / name)
        name = "t3_cfg.safetensors"
        edited = transform(load_file(str(base / name), device="cpu"))
        save_file(edited, str(staging / name))
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        apply(args.base_dir, args.output_dir)
