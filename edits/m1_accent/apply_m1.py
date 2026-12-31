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
    # Back-project class contrasts through the frozen final RMSNorm scale.
    # Apply the resulting vector only to localized SwiGLU value columns.
    axes = [
        ("e_tail", FACE, FACE_END, [(21,1623,1),(25,2932,1),(25,3356,-1),
                                     (27,1284,-.7),(27,550,-1),(28,1977,-1)]),
        ("o_tail", GOAT, GOAT_END, [(24,2200,1),(26,745,1),(28,344,-1),
                                     (29,2585,-.6),(29,1288,-.35)]),
        ("tap_axis", STOPS, TAPS, [(22,1113,1), (24,2205,-1), (25,2257,-1),
                                 (25,1117,-1), (25,1627,-.5)]),
        ("face_axis", FACE, FACE_END, [(20,1077,1),(21,652,-1),(23,1565,-1),
                                        (24,4036,1),(25,300,-.6)]),
        ("goat_axis", GOAT, GOAT_END, [(19,4069,1),(21,3263,1),(22,2938,1),
                                        (25,3456,1),(26,61,1)]),
    ]
    for option,onset,offset,locations in axes:
        gain = config.get(option,0)
        if not gain:
            continue
        axis = (w[list(onset)].mean(0)-w[list(offset)].mean(0))*state["tfmr.norm.weight"]
        axis = axis/axis.norm()
        if option == "tap_axis" and config.get("narrow"):
            locations = [(24,2205,-1), (25,2257,-1), (25,1117,-1)]
        for layer,unit,weight in locations:
            key = f"tfmr.layers.{layer}.mlp.down_proj.weight"
            value = state[key].clone()
            value[:,unit] += (gain*weight)*axis
            state[key] = value
    if config.get("route"):
        # SwiGLU values. Match sign at the receiver and normalize the stop
        # prototype to the original source column's Euclidean length.
        for layer,unit,sign,dest,target,polarity in [
            (22,1113,1,22,3033,1), (24,2205,-1,24,2964,1),
            (25,2257,-1,26,1340,-1), (25,1117,-1,26,1340,-1),
            (25,1627,-1,26,1340,-1),
        ]:
            key = f"tfmr.layers.{layer}.mlp.down_proj.weight"
            value = state[key].clone()
            proto = state[f"tfmr.layers.{dest}.mlp.down_proj.weight"][:,target]
            col = value[:,unit]
            scale = col.norm()/proto.norm()
            col.mul_(1-config.get("erase",1)).add_(proto*scale*sign*polarity*config["route"])
            state[key] = value
    if config.get("lag"):
        # Static phase delay in high-frequency rotary planes of alignment heads.
        # Only the first eight planes, checked against the resident frequencies.
        theta = -config["lag"] * (500000.0 ** (-torch.arange(8,dtype=torch.float64)/32))
        cos, sin = theta.cos().float()[:,None], theta.sin().float()[:,None]
        for layer,head in ((6,9),(12,15),(13,11)):
            k = f"tfmr.layers.{layer}.self_attn.q_proj.weight"
            proj = state[k].clone()
            a = head*64
            x, y = proj[a:a+8].clone(), proj[a+32:a+40].clone()
            proj[a:a+8] = x*cos-y*sin
            proj[a+32:a+40] = x*sin+y*cos
            state[k] = proj
    if config.get("boundary"):
        text = state["text_emb.weight"].clone()
        text[2].lerp_(text[7], config["boundary"])
        state["text_emb.weight"] = text


@torch.no_grad()
def acoustic(state, config):
    w = state[FLOW]
    updated = w.clone()
    for start,end in ((FACE,FACE_END),(GOAT,GOAT_END)):
        select = neighborhood(w,end,config.get("v_width",12))
        axis = w[list(start)].mean(0)-w[list(end)].mean(0)
        updated[select] += config.get("vowel",0)*axis
    state[FLOW] = updated
    if config.get("context"):
        proto = json.loads(Path("experiments/m1/flow_axes.json").read_text())
        matrix = "flow.encoder_proj.weight"
        base = state[matrix]
        result = base.clone()
        for row in proto.values():
            axis = torch.tensor(row["axis"],dtype=base.dtype)
            key = torch.tensor(row["key"],dtype=base.dtype)
            result -= config["context"]*torch.outer(base @ axis,key)
        state[matrix] = result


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
        if config.get("vowel") or config.get("context"):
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
