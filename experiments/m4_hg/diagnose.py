"""Compare English text contrasts after identical, naturally emitted speech prefixes."""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import VOWEL, inputs, observations, replay


def r(x):
    return round(float(x), 4)


@torch.inference_mode()
def carrier_deltas(t3, obs, device):
    # The four native English lines have equal-length text prefixes. Replay
    # their actual tokenized inputs with the same short speech histories for a
    # causal diagnostic. Never synthesize or score from this measurement.
    names = ("face","price","dress","open")
    prefixes = torch.cat([inputs(obs[k], device)[:1, :obs[k]["first"]] for k in names])
    assert len(set(obs[k]["first"] for k in names)) == 1
    out = {}
    for carrier in names:
        row = obs[carrier]
        first = row["first"]
        speech = inputs(row, device)[:1, first:first + VOWEL[carrier]+4]
        x = torch.cat([prefixes, speech.expand(4,-1,-1)],dim=1)
        y = t3.tfmr(inputs_embeds=x, output_hidden_states=True, use_cache=False)
        out[carrier] = torch.stack([h[:, -6:] for h in y.hidden_states])
    return out


@torch.inference_mode()
def main(backend, payload, out):
    t3 = backend._runner.model.t3
    obs = observations()
    pairs = carrier_deltas(t3, obs, backend.device)
    layers = [12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 27, 28]
    result = {}
    activations = {i: [] for i in layers}
    for k in ("M4_01","M4_02","eng","negative","face","price","dress","open"):
        x = inputs(obs[k],backend.device)
        a, _ = replay(t3, x, layers, "out")
        for i in layers:
            activations[i].append(a[i].flatten(0,1))
    for i in layers:
        m = t3.tfmr.layers[i].mlp
        values = torch.cat(activations[i])
        out_norm = m.down_proj.weight.norm(dim=0)
        energy = values.square().mean(0).sqrt() * out_norm
        peak = values.abs().amax(0) * out_norm
        bound = m.gate_proj.weight.norm(dim=1) * m.up_proj.weight.norm(dim=1) * out_norm
        idx = (energy / energy.median() + peak / peak.median() + bound / bound.median()).argsort()[:4]
        record = {"units":[[j,r(energy[j]/energy.median()),r(peak[j]/peak.median()),r(bound[j]/bound.median())]
                          for j in idx.tolist()]}
        states = torch.stack([z[i+1] for z in pairs.values()])
        for name, a, b in [("men",2,1), ("meh",3,1), ("face",0,1)]:
            delta = states[:,a] - states[:,b]
            record[name] = {
                "norm":[r(d) for d in delta.norm(dim=-1).mean(0)],
                "agreement":[r(d) for d in F.normalize(delta,dim=-1).mean(0).norm(dim=-1)],
                "ratio":r((delta.norm(dim=-1) / states[:,b].norm(dim=-1)).mean()),
            }
        record["overlap"] = [r(d) for d in F.cosine_similarity(states[:,2]-states[:,1],
                                    states[:,3]-states[:,1], dim=-1).mean(0)]
        result[i] = record
    (out / "directions.json").write_text(json.dumps(result))
    return {"layers":layers}
