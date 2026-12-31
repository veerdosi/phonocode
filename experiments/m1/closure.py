"""Inspect voiced flap vs full coronal neighbors before editing the flow decoder."""
import json
import torch
from torch.nn.functional import normalize
from experiments.m1.worker import ROOT

# Hand-checked isolated sequences. Indices are 25 Hz semantic units.
WEAK = (945,189,109,216,223,946,139,141,867,231,136,151,864,783)
PLAIN = (303,2247,4434,2733,4677,546)
CLUSTER = (303,1275,1032,60,2490,789)
PROTECT = (165,732,330,1059,1707,2160,2166,2139,2112,4299,6454,5648,6377)


def regions(flow, head, emb, width):
    reps = []
    for w in (flow,head,emb):
        t = w[:6561].float()
        reps.append(normalize(t-t.mean(0)))
    x = normalize(torch.cat(reps,1))
    choices = (x[list(WEAK)] @ x.T).topk(width,dim=1).indices
    all_rows = torch.unique(choices)
    diff = normalize(x[list(WEAK)].mean(0),dim=0)
    score = x @ diff
    keep = score[all_rows] >= score[list(WEAK)].min()
    indices = set(all_rows[keep].tolist()).union(WEAK) - set(PLAIN+CLUSTER+PROTECT)
    return sorted(indices)


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    tables = (model.s3gen.flow.input_embedding.weight,model.t3.speech_head.weight,model.t3.speech_emb.weight)
    lines = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        lines.update(json.loads((ROOT/"runs"/run/"trace.json").read_text()))
    scores = {}
    for width in (1,3,6,12):
        select = regions(*tables,width)
        report = {}
        for k,v in lines.items():
            hits = []
            for j,t in enumerate(v["tokens"]):
                if t in select:
                    f,p = min(v["phones"],key=lambda x:abs(.5*x[0]-j))
                    hits.append([j,t,p,j-f//2])
            if hits:
                report[k] = hits
        scores[width] = dict(rows=select,hits=report)
    (out/"closure.json").write_text(json.dumps(scores,ensure_ascii=False))
    return {"n":len(lines)}
