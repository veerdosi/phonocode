"""Construct a guarded readout direction from the two original isolated tap lists."""
import json
import numpy as np
import torch
from experiments.m1.pivot import guarded_axis
from experiments.m1.closure import PLAIN, CLUSTER
from experiments.m1.worker import ROOT


@torch.inference_mode()
def main(backend,payload,out):
    trace = {}
    x = {}
    for run in ("m1_trace_aligned","m1_vowels","m1_connected"):
        folder = ROOT/"runs"/run
        items = json.loads((folder/"trace.json").read_text())
        trace.update(items)
        cache = np.load(folder/"lens.npz")
        for k,row in items.items():
            x[k] = torch.from_numpy(cache[k+"_head"]).double()[:len(row["tokens"])]
    head = backend._runner.model.t3.speech_head.weight.detach().cpu().double()
    keys = ("weak","link")
    negatives = ("strong","cluster","clear","face","goat","mid","back","quick","beat")
    def phones(name,markers):
        return [i//2 for i,p in trace[name]["phones"] if p in markers]
    def center(names,markers,offset=0):
        return torch.cat([x[k][[j+offset for j in phones(k,markers)]] for k in names]).mean(0)
    protect = [center(keys,{"ɾ"},offset=j) for j in (-2,-1,1,2)]
    protect += [center(negatives+keys,{p}) for p in ("t","d","ð","p","k","b","s","ɹ","n","l","ɚ","i","ɪ","iː","eɪ","oʊ","ə")]
    protect += [x[k].mean(0) for k in ("weak","link","clear","strong","cluster","face","goat")]
    target = center(keys,{"ɾ"})
    result = {}
    stops = sorted(set(PLAIN + CLUSTER))
    for label,block in [("plain",protect[:4]), ("guarded",protect)]:
        direction = guarded_axis(target,block)
        response = {}
        for k in ["weak","link","liquid","carry","count","time","strong","cluster","noise","reader","slow","quick","beat"]:
            score = x[k] @ direction
            inds = phones(k,{"ɾ"})
            z = x[k] @ head.T
            neg = torch.ones(len(z),dtype=torch.bool)
            neg[inds] = False
            summary = {}
            for gain in (4,6,8,10,12):
                u = z.clone()
                u[:,stops] += gain*score[:,None]
                p = u.softmax(-1)[:,stops].sum(1)
                dp = p-z.softmax(-1)[:,stops].sum(1)
                j = int((dp*neg).argmax())
                summary[gain] = dict(at=[round(float(p[i]),3) for i in inds],
                                     outside=[j,round(float(dp[j]),2)],spill=round(float(dp[neg].relu().sum()),3))
            response[k] = dict(positives=[[i,round(float(score[i]),2)] for i in inds],
                               peaks=[(j,round(float(score[j]),2)) for j in score.topk(6).indices.tolist()],
                               summary=summary)
        result[label] = dict(norm=float(direction.norm()),response=response,axis=direction.tolist(),stops=stops)
    (out/"tap_key.json").write_text(json.dumps(result))
    return {"rows":len(stops)}
