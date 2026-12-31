"""Aggregate verified screens into a compact, reviewable evidence ledger."""
import csv
import argparse
import json
from pathlib import Path

METRICS = ("whisper_en_wer","whisper_en_cer","ctc_ipa_per","m1_diphthong_rate",
           "m1_us_flap_rate","speaker_cosine_sim","npvi","duration_sec","clipping_rate",
           "monophthong_steadiness","retroflex_proxy_score","sanity_ok")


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
        for r in map(json.loads,(root/"per_utterance.jsonl").read_text().splitlines()):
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
