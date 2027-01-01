"""Aggregate verified screens into a compact, reviewable evidence ledger."""
import csv
import argparse
import json
import math
from pathlib import Path

METRICS = ("whisper_en_wer","whisper_en_cer","ctc_ipa_per","m1_diphthong_rate",
           "m1_us_flap_rate","speaker_cosine_sim","npvi","duration_sec","clipping_rate",
           "monophthong_steadiness","retroflex_proxy_score","sanity_ok")


def verify_pair(root, candidate):
    control = root.with_name(root.name+"_random")
    other = json.loads((control/"audit.json").read_text())
    assert other["control_for"]==root.name
    # Early screen manifests predate the explicit control-seed field.
    # The synthesis seed is independently recorded in every utterance.
    if "seed" in other:
        assert other["seed"]==1337
    assert candidate["immutable_sha256"]==other["immutable_sha256"]
    assert set(candidate["layers"])==set(other["layers"])
    for name,a in candidate["layers"].items():
        b = other["layers"][name]
        assert a["file"]==b["file"] and a["changed_params"]==b["changed_params"]
        assert math.isclose(a["l2_norm"],b["l2_norm"],rel_tol=1e-5)
    def ids(folder):
        return [r["id"] for r in map(json.loads,(folder/"per_utterance.jsonl").read_text().splitlines())]
    assert ids(root)==ids(control)


def collect():
    records = []
    for path in sorted(Path("runs").glob("m1_*/per_utterance.jsonl")):
        root = path.parent
        source = root.with_name(root.name.removesuffix("_rest").removesuffix("_full"))
        audit = source/"audit.json"
        if not audit.exists():
            continue
        meta = json.loads(audit.read_text())
        report = json.loads((source/"constraints.json").read_text())
        assert report["passed"]
        if root==source and meta["config"]:
            verify_pair(root,meta)
        for r in map(json.loads,(root/"per_utterance.jsonl").read_text().splitlines()):
            synth = r["synth_meta"]
            assert Path(synth["active_weights"]).name==source.name
            assert synth["seed"]==1337 and synth["audio_prompt_path"] is None
            assert synth["decoding_kwargs"]=={"exaggeration":.5,"cfg_weight":.5,"temperature":.8,
                                              "top_p":1.0,"min_p":.05,"repetition_penalty":1.2}
            assert synth["official_wsp_compliant"] and r["text"]==synth["text"]
            assert (root/"wavs"/(r["id"]+".wav")).stat().st_size>44
            if r["id"].startswith(("M1","R0")):
                records.append({"run":root.name,"prompt":r["id"],
                                "parameters":report["changed_param_count"],"l2":report["overall_l2_norm"],
                                "layers":json.dumps({k:[v["changed_params"],v["l2_norm"],v["linf_norm"]]
                                                     for k,v in meta["layers"].items()}),
                                "config":json.dumps(meta["config"],sort_keys=True),
                                **{m:r[m] for m in METRICS},
                                "IPA":r["ctc_ipa_text"],"Whisper":r["whisper_v3_en_text"]})
    with Path("experiments/m1/screens.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def intervals(run):
    records = json.loads((Path("runs")/run/"intervals.json").read_text())
    with Path("experiments/m1/intervals.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals",help="Experiment ID of a completed screen_ci RPC")
    args = parser.parse_args()
    collect()
    if args.intervals:
        intervals(args.intervals)
