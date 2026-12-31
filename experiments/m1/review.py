"""Assemble paired audio and all reported metric means from completed official runs."""
import hashlib
import json
import math
import shutil
import wave
from pathlib import Path

ROOT = Path("runs")
DEST = Path("m1_review")
NAMES = ("stage0_base", "m1_final", "m1_random_control")
IDS = ("M1_01", "M1_04", "M1_08", "R0_01", "R0_03", "R0_06")


def read(run, file):
    return json.loads((ROOT/run/file).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(section):
    if not section or section.get("delta_mean") is None:
        return "—"
    return "{delta_mean:+.4f} [{ci_low:+.4f}, {ci_high:+.4f}] ({n_paired})".format(**section)


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def validate():
    edits = []
    rows = []
    for name in NAMES[1:]:
        a = read(name,"audit.json")
        c = read(name,"constraints.json")
        assert c["passed"] and c["official_wsp_compliant"] and not c["violations"]
        assert a["layers"] == {k:v for k,v in c["layers"].items() if v["changed_params"]}
        edits.append(a)
        utterances = list(map(json.loads,(ROOT/name/"per_utterance.jsonl").read_text().splitlines()))
        assert len(utterances)==48
        for r in utterances:
            synth = r["synth_meta"]
            assert synth["active_weights"]==c["edited_dir"] and synth["seed"]==1337
            assert synth["audio_prompt_path"] is None and synth["official_wsp_compliant"]
            assert r["speaker_reference_mode"]=="per_utterance_base"
            assert r["speaker_embedder"]=="chatterbox_ve"
        rows.append({r["id"]:r for r in utterances})
    assert edits[0]["immutable_sha256"]==edits[1]["immutable_sha256"]
    assert edits[0]["script_sha256"]==sha(Path("edits/m1_accent/apply_m1.py"))
    assert edits[0]["layers"].keys()==edits[1]["layers"].keys()
    for k,a in edits[0]["layers"].items():
        b = edits[1]["layers"][k]
        assert a["file"]==b["file"] and a["changed_params"]==b["changed_params"]
        assert math.isclose(a["l2_norm"],b["l2_norm"],rel_tol=1e-5)
    return rows


def collect_audio():
    for run, name in zip(NAMES,("base",*NAMES[1:])):
        folder = DEST/name
        folder.mkdir(parents=True,exist_ok=True)
        for key in IDS:
            src = ROOT/run/"wavs"/(key+".wav")
            dst = folder/src.name
            shutil.copyfile(src,dst)
            with wave.open(str(dst),"rb") as w:
                assert w.getframerate()==24000 and w.getnchannels()==1 and w.getnframes()>0
            assert sha(src)==sha(dst)


def report():
    rows = validate()
    collect_audio()
    docs = [read(name,"metrics.json") for name in NAMES]
    versus = read("m1_final","vs_control.json")
    for doc in docs:
        assert doc["num_utterances"]==48 and doc["seed"]==1337 and doc["audio_prompt_path"] is None
    out = ["## Verified perturbation","", "| Tensor | Changed | L2 | Random L2 | L∞ | Random L∞ |",
           "|---|---:|---:|---:|---:|---:|"]
    edits = [read(name,"constraints.json") for name in NAMES[1:]]
    for key,v in edits[0]["layers"].items():
        if v["changed_params"]:
            ctrl = edits[1]["layers"][key]
            out.append(f"| `{v['file']} / {key}` | {v['changed_params']:,} | {v['l2_norm']:.9g} | "
                       f"{ctrl['l2_norm']:.9g} | {v['linf_norm']:.9g} | {ctrl['linf_norm']:.9g} |")
    out.extend(["",f"Overall {edits[0]['changed_param_count']:,} of {edits[0]['total_param_count']:,} "
                f"editable scalars changed. Total L2 {edits[0]['overall_l2_norm']:.10g} "
                f"and control L2 {edits[1]['overall_l2_norm']:.10g}.",
                "", "## Paired comparisons", "",
                "Each delta is final minus the indicated reference. Brackets show paired 95% bootstrap intervals "
                "over prompts (2,000 resamples, seed 42). Parentheses give valid pairs. Means use all valid values "
                "in each arm. A missing value is not zero. Multiple exploratory comparisons use the same development set.",
                "", "Speaker similarity uses the frozen voice encoder and each prompt’s Stage 0 waveform. "
                "Stage 0 compares against itself. The IPA recognizer counts all relevant phones across the utterance. "
                "A lower rate alone cannot establish a retroflex closure or a steady vowel."])
    for group in ("M1_accent","R0_us_english_regression","overall","M2_phonetics","M3_romanized_hindi","M4_codeswitch"):
        scope = [d if group=="overall" else d["per_milestone"] for d in docs]
        sets = [s[group] for s in scope]
        def deltas(b):
            return b["overall"] if group=="overall" else b["per_milestone"][group]
        base, ctrl = deltas(docs[1]["paired_bootstrap_vs_baseline"]), deltas(versus)
        out.extend(["",f"### {group} · {sets[0].get('count',48)}", "",
                    "| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |",
                    "|---|---:|---:|---:|---:|---:|"])
        for metric in sets[0]["means"]:
            values = [s["means"].get(metric) for s in sets]
            if all(v is None for v in values):
                continue
            key = metric.removesuffix("_rate") if metric not in base else metric
            out.append("| "+ " | ".join([metric,*map(fmt,values),paired(base.get(key)),paired(ctrl.get(key))])+" |")
    out.extend(["","## Prompt checks","","Each cell lists Stage 0 / final / random.","",
                "| Prompt | English WER | Diphthong | Tap | nPVI | Speaker cosine |", "|---|---|---|---|---|---|"])
    for key in docs[0]["per_utterance_metrics"]:
        if not key.startswith(("R0","M1")):
            continue
        values = [d["per_utterance_metrics"][key] for d in docs]
        fields = ["whisper_en_wer","m1_diphthong_rate","m1_us_flap_rate","npvi","speaker_cosine_sim"]
        out.append("| "+key+" | "+" | ".join(" / ".join(fmt(r.get(f)) for r in values) for f in fields)+" |")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    body = report()
    notes = Path("experiments/m1/listening.md").read_text()
    (DEST/"SUMMARY.md").write_text(notes.rstrip()+"\n\n"+body)
