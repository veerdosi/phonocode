"""Compact the verified development screens without committing intermediate models."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("runs")
REPORTS = Path(__file__).with_name("evidence")
TRIALS = [
    ("A1","plan_a","ab"), ("A2","plan_b","ab"), ("B1","bind_a","c"),
    ("C1","phase_a","d"), ("C2","phase_b","e"), ("C3","phase_c","f"),
    ("D1","bridge_a","g"), ("D2","bridge_b","h"), ("D3","bridge_c","i"),
]
METRICS = ("m4_homograph_acc","whisper_en_wer","whisper_en_cer","whisper_hi_wer",
           "whisper_hi_cer","whisper_v3_devanagari_cer","whisper_v3_devanagari_wer",
           "ctc_hindi_cer","ctc_ipa_per","speaker_cosine_sim","monophthong_steadiness",
           "vowel_duration_ratio","retroflex_proxy_score","aspiration_proxy_score",
           "npvi","duration_sec","sanity_ok","silent_translation","whisper_v3_hallucination")


def read(run,filename):
    return json.loads((ROOT/run/filename).read_text())


def write(name,rows):
    with (REPORTS/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        table = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def rows(name,trial):
    record = read(name,"metrics.json")
    data = list(map(json.loads,(ROOT/name/"per_utterance.jsonl").read_text().splitlines()))
    if len(data)!=record["num_utterances"] or not record["official_wsp_compliant"]:
        raise ValueError(name)
    for r in data:
        if not r["synth_meta"]["active_weights"].endswith("/"+trial):
            raise ValueError("Wrong active weights")
        path = ROOT/name/"wavs"/(r["id"]+".wav")
        hg = r["homograph_result"] or {}
        yield dict(run=name,id=r["id"],ortho=hg.get("ortho_vote"),ipa=hg.get("ipa_vote"),
                   **{k:r[k] for k in METRICS},sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def intervals(record):
    for comparison in ("vs_base","vs_random"):
        b = record["base" if comparison=="vs_base" else "random"]
        for subset in ("R0","M4","by_pair"):
            for k,v in record[comparison].get(subset,{}).items():
                if k not in METRICS and subset!="by_pair":
                    continue
                yield dict(candidate=record["candidate"],reference=b,subset=subset,metric=k,
                           **{t:v[t] for t in ("n_paired","candidate_mean","baseline_mean",
                                               "delta_mean","ci_low","ci_high","B","seed")})


def main():
    REPORTS.mkdir(exist_ok=True)
    seen,measurements,layers,deltas = [],[],[],[]
    for trial,label,ci in TRIALS:
        candidate = "m4_"+label
        matched = read(candidate+"_random","matched_layers.json")["layers"]
        for name in (candidate,candidate+"_random"):
            r = read(name,"constraints.json")
            a = read(name,"audit.json")
            changed = {k:v for k,v in r["layers"].items() if v["changed_params"]}
            if (not r["passed"] or changed!=a["layers"] or set(changed)!=set(matched)
                    or not r["official_wsp_compliant"] or r["violations"]):
                raise ValueError(name)
            seen.append(dict(trial=trial,run=name,mechanism=a["config"].get("kind","random"),
                             changed=r["changed_param_count"],sparsity=r["sparsity_ratio"],
                             l2=r["overall_l2_norm"],linf=r["overall_linf_norm"],
                             t3_sha256=a["sha256"]["t3_cfg.safetensors"],
                             s3gen_sha256=a["sha256"]["s3gen.safetensors"]))
            for k,v in changed.items():
                target = matched[k]
                if (not math.isclose(v["l2_norm"],target["l2_norm"],rel_tol=1e-5)
                        or v["changed_params"]!=target["changed_params"]):
                    raise ValueError(k)
                layers.append(dict(run=name,**{m:v[m] for m in ("file","tensor_key","changed_params",
                    "total_params","sparsity","l2_norm","linf_norm")}))
            measurements.extend(rows(name,name))
            if trial in {"C3","D2","D3"}:
                measurements.extend(rows(name+"_screen",name))
        deltas.extend(intervals(read("m4_ci_"+ci,"paired.json")[candidate]))
        if trial in {"C3","D2","D3"}:
            deltas.extend(intervals(read("m4_ci_"+ci+"s","paired.json")[candidate+"_screen"]))
    for name,items in [("checkpoints",seen),("layers",layers),("screens",measurements),("intervals",deltas)]:
        write(name,items)
        print(name,len(items))


if __name__=="__main__":
    main()
