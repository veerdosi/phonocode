"""Read-only neighborhood and localization diagnostics on the unedited model."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend, payload, out):
    folder = ROOT/"runs"/"m1_trace_aligned"
    trace = json.loads((folder/"trace.json").read_text())
    lens = np.load(folder/"lens.npz")
    m = backend._runner.model
    spaces = {"head":m.t3.speech_head.weight[:6561], "emb":m.t3.speech_emb.weight[:6561],
              "flow":m.s3gen.flow.input_embedding.weight}
    report = {}
    for k, v in spaces.items():
        report[k] = {"norm":v.norm(dim=-1).mean().item(), "mean":v.mean(0).norm().item()}
    normed = [F.normalize(v-v.mean(0)) for v in spaces.values()]
    representations = torch.cat(normed,-1)
    r = F.normalize(representations)
    for name, row in trace.items():
        tokens = row["tokens"]
        ll = lens[name+"_ll"]
        h = torch.tensor(lens[name+"_head"], device=r.device)
        probs = m.t3.speech_head(h).softmax(-1)
        obs = []
        for frame, phone in row["phones"]:
            idx = min(len(tokens)-1,frame//2)
            code = tokens[idx]
            best = probs[idx].topk(8)
            obs.append(dict(ipa=phone,frame=frame,code=code,
                            neighbors=(r[code]@r.T).topk(12).indices.tolist(),
                            alternatives=best.indices.tolist(),probs=best.values.tolist(),
                            lens=ll[idx].tolist()))
        report[name] = obs
    (out/"neighborhood.json").write_text(json.dumps(report,ensure_ascii=False))
    return {"names":list(report)}
