"""Evaluate the 3^8 speech-code hypothesis on the frozen dictionaries.

The code ID alone suggests this factorization. Check it in all three
dictionaries and on the isolated phonetic landmarks before using it.
No code ID is intercepted or substituted during synthesis.
"""
import json
import statistics

import torch
import torch.nn.functional as F

from experiments.m1.nucleus import GROUPS
from experiments.m1.worker import ROOT


def digits(code):
    return tuple(code // 3**i % 3 for i in range(8))


def neighbors(codes, position):
    """Triplets sharing all other coordinates, without frequency weights."""
    step = 3**position
    anchors = sorted({code - step * digits(code)[position] for code in codes})
    return [[a, a+step, a+2*step] for a in anchors]


def effects(w, rows):
    triplets = w[torch.tensor(rows)]
    step = triplets[:, 2] - triplets[:, 0]
    curvature = triplets[:, 1] - .5 * (triplets[:, 0] + triplets[:, 2])
    def report(x):
        direction = F.normalize(x, dim=-1)
        n = len(direction)
        return round(float((direction.sum(0).square().sum()-n)/(n*(n-1))), 4)
    return dict(linear=report(step), middle=report(curvature))


def landmarks():
    frames = json.loads((ROOT/"runs"/"m1_lpc"/"trajectory.json").read_text())
    result = {}
    for name, examples in (("front", ("face","ay")), ("back", ("goat","oh"))):
        codes = {i for k,r in GROUPS.items() if k.startswith(name) for i in r}
        vowels = [(c, f1, f2) for k in examples for c,db,f1,f2,*_ in frames[k]
                  if c in codes and db > -35 and 210 < f1 < 800 and 600 < f2 < 2800]
        def median(rows):
            return [len(rows), *(statistics.median(s) for s in zip(*rows))]
        result[name] = [[median([(a,b) for c,a,b in vowels if digits(c)[j]==level])
                         for level in range(3)] for j in range(8)]
    return result


@torch.inference_mode()
def main(backend,payload,out):
    m = backend._runner.model
    result = {"formants":landmarks(),"geometry":{}}
    for name, matrix in (("output",m.t3.speech_head.weight),
                         ("feedback",m.t3.speech_emb.weight),
                         ("decoder",m.s3gen.flow.input_embedding.weight)):
        w = matrix[:6561].detach().cpu().float()
        u = F.normalize(w - w.mean(0))
        # A fixed permutation controls for broad correlations among all codes.
        reference = torch.arange(len(u))
        scrambled = (reference*251+1117) % len(u)
        info = {"scrambled":float((u*u[scrambled]).sum(1).mean())}
        for j in range(8):
            triples = neighbors(range(6561),j)
            z = u[torch.tensor(triples)]
            probe = {"adjacent":float((z[:,1:]*z[:,:2]).sum(2).mean()),
                     "outer":float((z[:,0]*z[:,2]).sum(1).mean())}
            for region in ("front","back"):
                ids = {i for k,r in GROUPS.items() if k.startswith(region) for i in r}
                probe[region] = effects(w, neighbors(ids,j))
            info[j] = probe
        result["geometry"][name] = info
    (out/"ternary.json").write_text(json.dumps(result,indent=2))
    return {"dictionaries":3}
