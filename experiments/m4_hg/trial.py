"""Verify and screen both arms with the same prompts on the same GPU."""
import runpy

from experiments.m4_hg.worker import ROOT


def main(backend, payload, out):
    build = runpy.run_module("experiments.m4_hg.build")["main"]
    evaluate = runpy.run_module("experiments.m4_hg.evaluate")["main"]
    results = {}
    for name, source in [(out.name, None), (out.name + "_random", out.name)]:
        folder = ROOT / "runs" / name
        folder.mkdir(exist_ok=True)
        args = {"control_for": source} if source else {"config": payload["config"]}
        results[name] = build(backend, args, folder)
        results[name]["evaluation"] = evaluate(backend, {"ids": payload["ids"]}, folder)
    return results
