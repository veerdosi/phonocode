"""Build each candidate and matched control before locked diagnostic synthesis."""
import runpy
from experiments.m1.worker import ROOT


def main(backend, payload, out):
    build = runpy.run_module("experiments.m1.build")["main"]
    diagnose = runpy.run_module("experiments.m1.diagnose")["main"]
    results = {}
    for name, source in [(out.name,None), (out.name+"_random",out.name)]:
        folder = ROOT/"runs"/name
        folder.mkdir(exist_ok=True)
        args = {"control_for":source} if source else {"config":payload["config"]}
        results[name] = build(backend,args,folder)
        results[name]["evaluation"] = diagnose(backend,{"ids":payload["ids"]},folder)
    return results
