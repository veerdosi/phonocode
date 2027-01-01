"""Offline, deterministic monolingual M1 weight transform. CPU only."""
import argparse
import json
import math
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
# Post-s tokens in the original cluster line plus still, stem, stall and stick.
SHORT_LAG = (303, 1275, 1032, 60, 2490, 789, 2247, 3462, 2733)
# Native column signs from register.py with shared=True. Two pairs of
# isolated contrasts agree at both observed uses of the frozen projection.
REGISTER = {
    "stop": ((717, 1), (273, -1), (110, -1), (990, -1), (70, -1), (568, -1),
             (90, -1), (521, -1), (687, -1), (654, -1), (734, -1), (171, 1),
             (456, -1), (333, -1), (635, 1), (424, 1), (15, 1), (1018, -1),
             (266, -1), (114, -1), (199, -1), (656, -1), (876, -1), (127, -1)),
    "round": ((823, 1), (110, -1), (273, -1), (431, -1), (441, -1), (146, -1),
              (318, -1), (954, -1), (455, -1), (687, -1), (1018, -1), (199, 1),
              (805, -1), (535, 1), (656, 1), (142, -1), (941, 1), (479, 1),
              (292, -1), (633, 1), (111, -1), (350, 1), (736, 1), (171, 1)),
}
# Noncoronal closures, velars and sibilants in tech, take, open, stop, steam.
PROTECT = (84, 165, 732, 330, 1059, 1707, 2160, 2166, 2139, 2112, 4299, 6454, 5648, 6377)
LINK = (867, 231, 136, 151, 864, 783)
# Reference speech codes for r-colored and open vowel nuclei, mid back,
# high front, lax high, d, s, l, FACE, f, v, voiced dental, labial and
# velar stops, z, schwa, n, and the approximant r. Each list is one guard.
GUARDS = (
    (947,874,6247,4349,1441,2486,4077), (1457,2759,3412,5599,3323,2324,5591),
    (5093,704,2887,470,4600,5044,398), (2535,2283,2343,2666,4315,4994,5750),
    (4050,4442,125,3887,3875,422,2261), (3831,1851,1041,228,2421,384),
    (5648,6211,5725,6376,6457,6453,6454), (5003,548,545,4289,4292,4288,3559),
    (5119,2327,4542,8,3836,2192,2204), (6453,6537,6534,4320),
    (4185,4597,460,6462), (3918,1272,66,6372,2088,4269),
    (4077,2166,2112,2139,2160,2136,2169), (2163,2166,2139,2172,2175,2160,1888),
    (1869,84,1707,1383,1221,732,81), (5644,6455,6374),
    (221,137,330,3918,4512,1272,2261), (3670,3100,5937,1563,916,6015,5934),
    (4077,6553,2179,4366,6291,6554,2142),
)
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


def revise_text(base, config):
    """Rotate spelling rows toward mid vowels in the native text basis."""
    revised = base.clone()
    def unit(x):
        return torch.nn.functional.normalize(x, dim=-1)

    def prototype(*rows):
        return unit(base[list(rows)].mean(0))

    def shift(rows, delta, dose):
        if not dose:
            return
        x = revised[list(rows)]
        revised[list(rows)] = x.norm(dim=1,keepdim=True)*unit(unit(x) + dose*unit(delta))

    face = prototype(651,664,665)
    dress, fleece = prototype(436,666,667), prototype(646,660,661)
    goat = prototype(652,677,678)
    thought, goose = prototype(649,672,673), prototype(647,681,682)
    e = unit(.65*dress+.35*fleece) - face
    o = unit(.75*thought+.25*goose) - goat
    # ay, ain, way, ate, ace, ake, they, ation. Ambiguous ak and ap get less.
    # No spelling changes, and no per-prompt or at-inference logic.
    front, back = config.get("front",0),config.get("back",0)
    shift((88,137,180,186,238,245,141,158), e, front)
    shift((213,155), e, .6*front)
    # go, so, know, over. Ambiguous ow, ro, lo, op, ome, mo, no and co.
    shift((119,123,209,253), o, back)
    shift((69,89,99,161,129,115,95,174), o, .6*back)
    shift((33,114),prototype(33)-prototype(471),config.get("oral",0))
    if config.get("secondary"):
        # Corresponding unstressed and secondary-stress rows in the pinned
        # monolingual table. Keep the English spelling and original row norm.
        weak = (399,436,451,483,485,645,646,647,648,649,651,652,653,654,655,674)
        secondary = (669,667,663,680,686,671,661,682,684,673,665,678,688,690,692,676)
        rhythm = (unit(base[list(secondary)])-unit(base[list(weak)])).mean(0)
        # a, the, to, of, at, er, ed, en, es, ous
        shift((14,42,51,58,48,44,49,50,61,206),rhythm,config["secondary"])
    return revised


def program_channel(state, spec):
    """Rewrite one existing native SwiGLU coordinate with a guarded detector."""
    layer = spec["layer"]
    target = spec["target"]
    stage = spec.get("phase")
    source = "vowel_keys" if stage else "subspaces"
    tag = f"{target}_{layer}" + ("_"+stage if stage else "")
    stored = json.loads(Path("experiments/m1",source+".json").read_text())[tag]
    idx = stored["spare"][spec.get("slot",0)]
    key,common = (torch.tensor(stored[field],dtype=torch.float32) for field in ("contrast","common"))
    theta = spec.get("threshold",.4 if stage else .45)
    slope = spec.get("slope",7.)
    mix = spec.get("mix",.5 if stage else .6)
    gate = slope*(key-theta*common)
    up = key*mix+common*(1-mix)
    up /= torch.nn.functional.silu(torch.tensor(float(slope*(1-theta))))
    if target=="tap":
        start,end = STOPS,TAPS
    elif not spec.get("height"):
        nuclei = json.loads(Path("experiments/m1/pivots.json").read_text())
        row = nuclei["front" if target=="face" else "back"]
        start,end = row["steady"],row["close"]
        if spec.get("nucleus"):
            # Central frames of isolated rhymes, excluding low onsets,
            # high close frames and ambiguous high-vowel anchors.
            if target=="face":
                start = (359,467,440,278,143,287,1034,557,368,116,2204,2672)
                end = (350,620,4850,5101,5093,1043,1124,2492,377,1115)
            else:
                start = (704,2891,2585,4772,4844,5089,5015,5087)
                end = (641,2828,2912,5094,5096,5827,5830)
    w = state[HEAD]
    if spec.get("height"):
        from experiments.m1.height import contrast
        position,low = spec["height"]
        difference = contrast(w,target,position,low)
    else:
        difference = w[list(start)].mean(0)-w[list(end)].mean(0)
    direction = difference*state["tfmr.norm.weight"]
    direction /= direction.norm()
    gain = float(spec["gain"])
    # The two linear factors can be rescaled inversely without changing
    # the channel's contribution. Balance their norms for a compact edit.
    scale = math.sqrt(abs(gain)/float(up.norm()))
    prefix = f"tfmr.layers.{layer}.mlp."
    for projection,value in (("gate_proj",gate),("up_proj",scale*up),("down_proj",gain/scale*direction)):
        name = prefix+projection+".weight"
        weight = state[name].clone()
        if projection=="down_proj":
            weight[:,idx] = value
        else:
            weight[idx] = value
        state[name] = weight


@torch.no_grad()
def transform(state, config):
    w = state[HEAD]
    if config.get("register"):
        name = "cond_enc.perceiver.attn.proj_out.weight"
        weight = state[name]
        delta = weight.new_zeros(weight.shape[1])
        for group, gain in config["register"].items():
            for column, sign in REGISTER[group]:
                delta[column] += sign * gain
        # Preserve the orientation of columns that serve both contrasts.
        state[name] = weight * (1 + delta.clamp(-.9, .9))[None, :]
    for spec in config.get("channels",()):
        program_channel(state,spec)
    rows = neighborhood(w, TAPS, config["width"])
    key = w[list(TAPS)].mean(0) - w[:6561].mean(0)
    if config.get("link"):
        key = key.lerp(w[list(LINK)].mean(0) - w[:6561].mean(0), config["link"])
    key -= config.get("protect", 0) * (w[list(PROTECT)].mean(0) - w[:6561].mean(0))
    updated = w.clone()
    updated[list(STOPS)] += config["strength"] * key
    updated[rows] -= (0.4 * config["strength"]) * key
    if config.get("guarded"):
        item = json.loads(Path("experiments/m1/tap_axis.json").read_text())
        axis = torch.tensor(item["axis"],dtype=w.dtype)
        updated[item["stops"]] += config["guarded"]*axis
    if config.get("pivot"):
        proto = json.loads(Path("experiments/m1/pivots.json").read_text())
        for vowel, amount in zip(("front","back"),config["pivot"],strict=True):
            group = proto[vowel]
            axis = torch.tensor(group[config.get("basis","activation")], dtype=w.dtype)
            updated[group["steady"]] += amount*axis
            updated[group["close"]] -= (.35*amount)*axis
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
        ("early_axis", STOPS, TAPS, [(16,2420,.75),(18,2842,-1),
                                  (24,2205,-1),(25,2257,-1),(25,1117,-1)]),
        ("face_axis", FACE, FACE_END, [(20,1077,1),(21,652,-1),(23,1565,-1),
                                        (24,4036,1),(25,300,-.6)]),
        ("goat_axis", GOAT, GOAT_END, [(19,4069,1),(21,3263,1),(22,2938,1),
                                        (25,3456,1),(26,61,1)]),
    ]
    for option,onset,offset,locations in axes:
        gain = config.get(option,0)
        if not gain:
            continue
        desired = w[list(onset)].mean(0)
        original = w[list(offset)].mean(0)
        if option == "tap_axis" and config.get("short_lag"):
            short = w[list(SHORT_LAG)].mean(0)
            desired = short if config["short_lag"] == 1 else desired.lerp(short,config["short_lag"])
        if option == "tap_axis" and config.get("paired_suffix"):
            # Keep the three most significant digits fixed on both sides.
            if config["paired_suffix"] == "observed":
                desired = w[[c//243*243+60 for c in TAPS]].mean(0)
            elif config["paired_suffix"] == "balanced":
                desired = w[list(SHORT_LAG)].mean(0)
                original = w[[c//243*243+t%243 for c in SHORT_LAG for t in TAPS]].mean(0)
            else:
                raise ValueError(config["paired_suffix"])
        axis = (desired-original)*state["tfmr.norm.weight"]
        if option=="tap_axis" and config.get("null"):
            protect = torch.stack([w[list(ids)].mean(0)*state["tfmr.norm.weight"] for ids in GUARDS],1)
            q = torch.linalg.qr(protect,mode="reduced").Q
            axis -= config["null"] * (q @ (q.T @ axis))
        axis = axis/axis.norm()
        if option == "tap_axis" and config.get("profile"):
            locations = [(i,j,a*b) for (i,j,a),b in zip(locations,config["profile"],strict=True)]
        if option == "tap_axis" and config.get("narrow"):
            locations = [(24,2205,-1), (25,2257,-1), (25,1117,-1)]
        for layer,unit,weight in locations:
            if option == "tap_axis" and config.get("refine"):
                mode,portion = config["refine"]
                if mode not in ("gate","up"):
                    raise ValueError(mode)
                guard = json.loads(Path("experiments/m1/guards.json").read_text())[str(layer)]
                key = f"tfmr.layers.{layer}.mlp.{mode}_proj.weight"
                value = state[key].clone()
                target = torch.tensor(guard["key"],dtype=value.dtype)
                target *= guard["coefficients"][str(unit)][mode]
                value[unit].lerp_(target,portion)
                state[key] = value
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
    if config.get("tempo"):
        # Native within-head coordinates with large value changes as the
        # attended text position advances on all three original timing probes.
        for layer,head,sign,indices in (
            (6,9,1,(11,3,15)), (9,2,1,(42,39,2)),
            (13,11,-1,(18,52,21)), (14,12,-1,(34,6,50))):
            key = f"tfmr.layers.{layer}.self_attn.o_proj.weight"
            proj = state[key].clone()
            proj[:,[64*head+i for i in indices]] *= 1 + sign*config["tempo"]
            state[key] = proj
    if config.get("boundary"):
        text = state["text_emb.weight"].clone()
        text[2].lerp_(text[7], config["boundary"])
        state["text_emb.weight"] = text
    if any(config.get(k) for k in ("front","back","oral","secondary")):
        state["text_emb.weight"] = revise_text(state["text_emb.weight"],config)


@torch.no_grad()
def acoustic(state, config):
    w = state[FLOW]
    updated = w.clone()
    for start,end in ((FACE,FACE_END),(GOAT,GOAT_END)):
        select = neighborhood(w,end,config.get("v_width",12))
        axis = w[list(start)].mean(0)-w[list(end)].mean(0)
        updated[select] += config.get("vowel",0)*axis
    state[FLOW] = updated
    if config.get("acoustic_units"):
        native = json.loads(Path("experiments/m1/acoustic_axes.json").read_text())
        for name,(gain,toward_steady) in config["acoustic_units"].items():
            item = native[name]
            index = item["unit"]
            folder = "flow.encoder."+item["layer"]+".feed_forward."
            # One native SiLU neuron per phase. Response is one at the
            # prototype and near zero outside the protected vowel group.
            mask = torch.tensor(item["contrast"],dtype=torch.float32)
            center = torch.tensor(item["center"],dtype=torch.float32)
            steady = torch.tensor(item["steady"],dtype=torch.float32)
            delta = center.lerp(steady,toward_steady)
            for key,value in [
                ("w_1.weight",item["slope"]*mask),
                ("w_1.bias",-item["slope"]*item["threshold"]),
                ("w_2.weight",(gain/item["denom"])*delta),
            ]:
                param = state[folder+key].clone()
                if key=="w_2.weight":
                    param[:,index] = value
                else:
                    param[index] = value
                state[folder+key] = param
    if config.get("flow_values"):
        values = json.loads(Path("experiments/m1/values.json").read_text())
        for contrast,scale in config["flow_values"].items():
            for row in values[contrast]:
                key = row["key"]
                matrix = state[key].clone()
                factor = config.get("flow_ratio",{}).get(str(row["col"]),1.)
                matrix[:,row["col"]] += (scale*factor)*torch.tensor(row["delta"],dtype=matrix.dtype)
                state[key] = matrix
    if config.get("closure"):
        region = json.loads(Path("experiments/m1/closure_rows.json").read_text())
        choices = region[str(config.get("cluster_width",3))]
        cluster = (303,1275,1032,60,2490,789)
        delta = w[list(cluster)].mean(0)-w[sorted(set(TAPS+LINK))].mean(0)
        updated[choices] += config["closure"]*delta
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
    if config.get("flat"):
        proto = json.loads(Path("experiments/m1/flat_axes.json").read_text())
        matrix = "flow.encoder_proj.weight"
        base = state[matrix]
        result = base.clone()
        for name,row in proto.items():
            value = torch.tensor(row["transfer"],dtype=base.dtype)
            key = torch.tensor(row["key"],dtype=base.dtype)
            dose = config["flat"][int(name.endswith("identity"))]
            if name.startswith("back"):
                dose *= config.get("round_gain",1)
            result += dose*torch.outer(base @ value,key)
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
        if any(config.get(k) for k in ("vowel","context","closure","flat","flow_values","acoustic_units")):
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
