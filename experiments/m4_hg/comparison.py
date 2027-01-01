"""Paired candidate-minus-reference intervals, including paired homograph clusters."""
import json

from eval.bootstrap import paired_bootstrap_delta
from eval.eval_dev import SUMMARY_METRICS
from experiments.m4_hg.build import check_name
from experiments.m4_hg.worker import ROOT


def read(name):
    if name != "stage0_base":
        check_name(name)
    path = ROOT / "runs" / name / "per_utterance.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate prompt IDs")
    return by_id


def paired(a, b, ids, metric):
    return paired_bootstrap_delta(*({k: arm[k].get(metric) for k in ids} for arm in (a,b)))


def pair_scores(items, kind):
    pairs = {}
    for k, v in items.items():
        h = v["homograph_result"]
        if h is not None:
            row = pairs.setdefault(h["pair_id"], {})
            if h["sense_lang"] in row:
                raise ValueError("Duplicate sense in " + h["pair_id"])
            if h["partner_id"] not in items:
                raise ValueError("Incomplete homograph pair")
            mate = items[h["partner_id"]]["homograph_result"]
            if not mate or mate["partner_id"] != k or mate["pair_id"] != h["pair_id"]:
                raise ValueError("Non-reciprocal homograph pair")
            row[h["sense_lang"]] = int(h["homograph_correct"])
    if any(set(row) != {"en", "hi"} for row in pairs.values()):
        raise ValueError("Incomplete homograph pair")
    if kind == "strict":
        return {k: min(row.values()) for k, row in pairs.items()}
    if kind == "mean":
        return {k: sum(row.values())/2 for k, row in pairs.items()}
    return {k: row[kind] for k, row in pairs.items()}


def compare(a, b):
    if set(a) != set(b):
        raise ValueError("Unpaired prompt IDs")
    for k in a:
        if (a[k]["text"],a[k]["milestone"]) != (b[k]["text"],b[k]["milestone"]):
            raise ValueError(k)
        roles = ("pair_id","partner_id","sense_lang","surface_form")
        if any((a[k]["homograph_result"] or {}).get(field) !=
               (b[k]["homograph_result"] or {}).get(field) for field in roles):
            raise ValueError("Unmatched homograph metadata for " + k)
    sets = {"all":list(a)}
    for k, row in a.items():
        sets.setdefault(row["milestone"][:2],[]).append(k)
        if row["homograph_result"]:
            sets.setdefault("paired_prompts",[]).append(k)
    intervals = {}
    keys = (*SUMMARY_METRICS, "m4_homograph_acc", "monophthong_steadiness",
            "vowel_duration_ratio", "retroflex_proxy_score", "aspiration_proxy_score")
    for group, ids in sets.items():
        intervals[group] = {}
        for m in keys:
            info = paired(a,b,ids,m)
            if info["n_paired"]:
                intervals[group][m] = info
    if "paired_prompts" in sets:
        intervals["by_pair"] = {
            kind: paired_bootstrap_delta(pair_scores(a,kind), pair_scores(b,kind))
            for kind in ("strict","mean","hi","en")
        }
    return intervals


def main(backend, payload, out):
    results = {}
    for exp, ref, random in payload["arms"]:
        a = read(exp)
        baseline = read(ref)
        control = read(random)
        if not set(a) <= set(baseline):
            raise ValueError(exp)
        info = {"candidate":exp, "base":ref, "random":random,
                "vs_base":compare(a, {k: baseline[k] for k in a}),
                "vs_random":compare(a,control)}
        results[exp] = info
    (out / "paired.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    return {"arms":list(results), "resamples":2000, "seed":42}
