"""Build the selected standalone edit twice and compare both to the search arm."""
import json

import torch
from safetensors import safe_open

from experiments.m4_hg.build import CHECKPOINTS, SCRIPT, check_name, digest, main as build
from experiments.m4_hg.worker import ROOT


@torch.inference_mode()
def main(backend,payload,out):
    trial = check_name(payload["checkpoint"])
    if out.name != "m4_final" or trial==out.name:
        raise ValueError("Use a separate final checkpoint")
    other = ROOT/"runs"/"m4_replica"
    other.mkdir(exist_ok=True)
    both = (out,other)
    for dest in both:
        build(backend,{},dest)
    records = [json.loads((f/"audit.json").read_text()) for f in (ROOT/"runs"/trial,*both)]
    search,a,b = records
    if (a["layers"]!=b["layers"] or a["layers"]!=search["layers"]
            or a["sha256"]!=b["sha256"] or a["sha256"]!=search["sha256"]):
        raise ValueError("Mismatched audits or hashes")
    checked = {}
    for f,expected in a["sha256"].items():
        paths = [CHECKPOINTS/n/f for n in (trial,out.name,other.name)]
        if any(digest(path)!=expected for path in paths):
            raise ValueError("File digest mismatch "+f)
        if not f.endswith(".safetensors"):
            continue
        with safe_open(str(paths[0]),framework="pt") as src:
            names = set(src.keys())
            for path in paths[1:]:
                with safe_open(str(path),framework="pt") as rebuilt:
                    if names!=set(rebuilt.keys()):
                        raise ValueError(f)
                    for key in names:
                        x,y = src.get_tensor(key),rebuilt.get_tensor(key)
                        if x.dtype!=y.dtype or not torch.equal(x,y):
                            raise ValueError(key)
        checked[f] = len(names)
    result = dict(trial=trial,final=out.name,rebuild=other.name,
                  matches_trial=True,matches_rebuild=True,sha256=a["sha256"],
                  tensor_counts=checked, script_sha256=digest(SCRIPT),
                  results=[json.loads((d/"constraints.json").read_text())["passed"]
                           for d in (ROOT/"runs"/trial,*both)])
    (out/"replication.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
