"""Offline, deterministic monolingual M1 weight transform. CPU only."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE = Path("/home/users/ntu/veer001/phonocode_frozen/chatterbox_base")
T3 = "t3_cfg.safetensors"
S3 = "s3gen.safetensors"
HEAD = "speech_head.weight"

# Speech code anchors from isolated 25 Hz sequences aligned with CTC peaks.
TAPS = (945, 189, 109, 216, 223, 946, 139, 141)
STOPS = (303, 2247, 4434, 2733, 4677, 546, 1032, 2490, 60, 1275)
# Noncoronal closures, velars and sibilants in tech, take, open, stop, steam.
PROTECT = (84, 165, 732, 330, 1059, 1707, 2160, 2166, 2139, 2112, 4299, 6454, 5648, 6377)
LINK = (867, 231, 136, 151, 864, 783)
FLOW = "flow.input_embedding.weight"
# Onset vs high offglide anchors (32 ms LPC check on isolated rhymes).
FACE = (2303, 2420, 89, 2276, 8, 2195, 35, 2192, 2204, 116)
FACE_END = (467,476,2663,386,395,1124,1043,1367,314,5093,377,1115,350,620,2492,5101,4850,2897)
GOAT = (470,2915,5102,2900,5092,716,2888,653,704,2891)
GOAT_END = (632,641,2912,2819,5015,5087,5096,5827,5095,5830,4844,5098,2828,5099,4772,5094)
DEFAULT = {"strength": 1.0, "width": 4}


def neighborhood(weight, seeds, width):
    unit = torch.nn.functional.normalize(weight[:6561] - weight[:6561].mean(0))
    return sorted(set((unit[list(seeds)] @ unit.T).topk(width).indices.flatten().tolist()))


@torch.no_grad()
def transform(state, config):
    w = state[HEAD]
    rows = neighborhood(w, TAPS, config["width"])
    key = w[list(TAPS)].mean(0) - w[:6561].mean(0)
    if config.get("link"):
        key = key.lerp(w[list(LINK)].mean(0) - w[:6561].mean(0), config["link"])
    key -= config.get("protect", 0) * (w[list(PROTECT)].mean(0) - w[:6561].mean(0))
    updated = w.clone()
    updated[list(STOPS)] += config["strength"] * key
    updated[rows] -= (0.4 * config["strength"]) * key
    state[HEAD] = updated


@torch.no_grad()
def acoustic(state, config):
    w = state[FLOW]
    updated = w.clone()
    for start,end in ((FACE,FACE_END),(GOAT,GOAT_END)):
        select = neighborhood(w,end,config.get("v_width",12))
        axis = w[list(start)].mean(0)-w[list(end)].mean(0)
        updated[select] += config.get("vowel",0)*axis
    state[FLOW] = updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=json.loads, default={})
    args = parser.parse_args()
    base, out = args.base_dir.resolve(), args.output_dir.resolve()
    if base == out or base in out.parents or "phonocode_frozen" in out.parts:
        raise ValueError("Refusing to write into the frozen checkpoint tree")
    config = {**DEFAULT, **args.config}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        state = load_file(str(base/T3))
        transform(state, config)
        out.mkdir(parents=True, exist_ok=False)
        if config.get("vowel"):
            decoder = load_file(str(base/S3))
            acoustic(decoder, config)
            save_file(decoder, str(out/S3))
        else:
            shutil.copyfile(base/S3, out/S3)
        for name in ("ve.safetensors", "conds.pt", "tokenizer.json"):
            shutil.copyfile(base/name, out/name)
        save_file(state, str(out/T3))


if __name__ == "__main__":
    main()
