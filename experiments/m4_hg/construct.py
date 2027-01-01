"""Analytic channel edits from fixed, read-only contrast probes. No evaluation hooks."""
import torch

from experiments.m4_hg.diagnose import carrier_deltas
from experiments.m4_hg.features import (
    EN, HI, VOWEL, center, inputs, observations, project_off, replay,
)


def normalized(key, target):
    return key / (key @ target)


def speech_key(raw, obs, stable=False):
    examples = list(EN) + list(HI) + ["price", "dress", "front", "nasal", "negative", "decoy"]
    x = {k: z[0, obs[k]["first"]:] for k, z in raw.items()}
    text = torch.cat([raw[k][0, obs[k]["begin"]:obs[k]["first"]] for k in examples])
    null = torch.cat([raw[k][1, obs[k]["first"]:] for k in examples])
    refs = torch.cat([raw[k][:, :obs[k]["first"]].flatten(0, 1) for k in examples])
    common = torch.cat([x[k] for k in examples]).mean(0)
    span = (-1, 0, 1)
    mid = center(x, HI, span)
    word = center(x, EN+HI, span)
    protected = [common, text.mean(0), null.mean(0), refs.mean(0),
                 center(x, ("price","decoy"), span), center(x, ("dress","front"), span)]
    guard = [center(x, EN+HI, (j,)) for j in (-3,3,4)]
    if stable:
        # Strip differences in the most recent speech history. The first
        # version stopped responding as soon as a front vowel appeared.
        for j in (0, 1, 2):
            for name in ("price", "dress", "open"):
                guard.append(x[name][VOWEL[name]+j] - x["face"][VOWEL["face"]+j])
        guard += [torch.stack([x[k][2:6].mean(0) for k in HI]).mean(0),
                  center(x, EN+HI, (-2,)), center(x, ("M4_01",), (-1, 0, 1))]
        # In A1 the first vowel moved one code earlier. Null the difference
        # between its emitted history and Stage 0, with the *frozen* T3.
        # No teacher audio, learned map or new text is used here.
        guard.extend(x["feedback"][22+j] - x["M4_02"][23+j] for j in (0, 1, 2))
    key = project_off(mid, protected+guard+[center(x, EN+("e1",), (j,)) for j in span])
    lexical = project_off(word, protected+guard)
    # CFG uses a second branch with text removed. Its hidden-state mean is
    # different, so a speech-only offset can spuriously open on that branch.
    # In the complement of the two target centroids, depress the gates on
    # the null and prompt centroids. This does not change either target mean.
    q = torch.stack([project_off(u, [mid, word, common]) for u in
                     (null.mean(0), text.mean(0), refs.mean(0))])
    suppress = q.T @ torch.linalg.solve(q @ q.T, q.new_tensor([.75, .4, .4]))
    return normalized(lexical, word), normalized(key, mid), normalized(common, mid), suppress


@torch.inference_mode()
def plan(backend, cfg):
    if cfg["kind"] not in ("plan", "sustain"):
        raise ValueError(cfg)
    layer, idx = 16, [26, 1524]
    t3 = backend._runner.model.t3
    obs = observations()
    # No screen or confirmation context is needed to construct a channel.
    names = (*EN, *HI, "e1", "price", "dress", "open", "front", "nasal", "negative", "decoy")
    raw = {k: replay(t3, inputs(obs[k], backend.device), [layer])[0][layer].double() for k in names}
    stable = cfg["kind"] == "sustain"
    if stable:
        feedback = observations(["m4_response_a"])["M4_02"]
        obs["feedback"] = feedback
        raw["feedback"] = replay(t3, inputs(feedback, backend.device), [layer])[0][layer].double()
    word, sense, bias, suppress = speech_key(raw, obs, stable)
    feature = .4 * word + .6 * sense - suppress
    low, high, slope = .76, 1.09, 17.
    gate = torch.stack([slope * (feature - level*bias) for level in (low, high)])
    # Native spoken minimal pairs, with histories held fixed up to each decision.
    paired = carrier_deltas(t3, obs, backend.device)
    h = torch.stack([a[layer+1, :, 1:4].double() for a in paired.values()]).mean((0, 2))
    face, price, dress, open_vowel = h
    direction = .75*dress + .25*open_vowel - .8*price - .2*face
    if stable:
        # Open syllable target. Include the frames when the control would
        # already be approaching the alveolar closure.
        late = torch.stack([a[layer+1, :, 3:6].double() for a in paired.values()]).mean((0, 2))
        direction = .5*(dress - price) + .5*(open_vowel - face) + .5*(late[3] - late[2])
    # Difference of two SiLU channels approximates a bounded ramp. Balance the
    # norms of the up and down factors without changing their outer product.
    linear = .5 * (bias + word)
    value = direction / (slope * (high-low))
    balance = (value.norm()/linear.norm()).sqrt()
    up = (linear * balance).repeat(2, 1)
    down = torch.stack([value, -value], dim=1) / balance
    return layer, idx, gate, up, down, {"value_norm": float(direction.norm()), "low": low,
                                        "high": high, "slope": slope}


def channels(layer, idx, gate, up, down):
    root = f"tfmr.layers.{layer}.mlp."
    return [(root+"gate_proj.weight", 0, idx, gate),
            (root+"up_proj.weight", 0, idx, up),
            (root+"down_proj.weight", 1, idx, down)]


@torch.inference_mode()
def construct(backend, cfg):
    import runpy
    if cfg["kind"] == "continuation":
        return runpy.run_module("experiments.m4_hg.continuation")["build"](backend,cfg)
    if cfg["kind"] == "sequence":
        return runpy.run_module("experiments.m4_hg.sequence")["build"](backend,cfg)
    if cfg["kind"] == "bridge":
        return runpy.run_module("experiments.m4_hg.bridge")["build"](backend,cfg)
    if cfg["kind"] in ("transition", "ahead"):
        return runpy.run_module("experiments.m4_hg.transition")["build"](backend,cfg)
    if cfg["kind"] == "segments":
        return runpy.run_module("experiments.m4_hg.segments")["build"](backend,cfg)
    if cfg["kind"] == "binding":
        return runpy.run_module("experiments.m4_hg.binding")["build"](backend,cfg)
    layer, idx, gate, up, down, note = plan(backend, cfg)
    return {"t3_cfg.safetensors": channels(layer, idx, gate, up, down)}, {
        "layer": layer, "units": idx, **note,
    }
