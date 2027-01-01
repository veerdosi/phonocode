"""Assemble paired audio and all reported metric means from completed official runs."""
import hashlib
import json
import math
import shutil
import statistics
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
    prompts = {r["id"]:r["text"] for r in map(json.loads,Path("data/dev_prompts.jsonl").read_text().splitlines())}
    assert len(prompts)==48
    edits = []
    rows = []
    for name in NAMES[1:]:
        a = read(name,"audit.json")
        c = read(name,"constraints.json")
        assert c["passed"] and c["official_wsp_compliant"] and not c["violations"]
        assert c["sha256_verified"] and c["ast_verified"]
        assert c["audio_prompt_path"] is None
        assert a["layers"] == {k:v for k,v in c["layers"].items() if v["changed_params"]}
        edits.append(a)
        utterances = list(map(json.loads,(ROOT/name/"per_utterance.jsonl").read_text().splitlines()))
        assert len(utterances)==48
        assert [r["id"] for r in utterances] == list(prompts)
        for r in utterances:
            synth = r["synth_meta"]
            assert synth["active_weights"]==c["edited_dir"] and synth["seed"]==1337
            assert synth["audio_prompt_path"] is None and synth["official_wsp_compliant"]
            assert synth["decoding_kwargs"]=={"exaggeration":.5,"cfg_weight":.5,"temperature":.8,
                                              "top_p":1.0,"min_p":.05,"repetition_penalty":1.2}
            assert synth["text"]==r["text"]==prompts[r["id"]]
            with wave.open(str(ROOT/name/"wavs"/(r["id"]+".wav")), "rb") as wav:
                assert wav.getnframes()==synth["num_samples"]
                assert wav.getframerate()==24000 and wav.getnchannels()==1
            assert r["speaker_reference_mode"]=="per_utterance_base"
            assert r["speaker_embedder"]=="chatterbox_ve"
        rows.append({r["id"]:r for r in utterances})
    assert edits[0]["immutable_sha256"]==edits[1]["immutable_sha256"]
    assert edits[0]["script_sha256"]==sha(Path("edits/m1_accent/apply_m1.py"))
    assert edits[1]["control_for"]=="m1_final" and edits[1]["seed"]==1337
    assert edits[1]["script_sha256"]==sha(Path("baselines/random_edit_control.py"))
    replicated = read("m1_final","replication.json")
    assert replicated["script_sha256"]==edits[0]["script_sha256"]
    assert replicated["scalar_checksum_test"] and replicated["tensors_bit_exact"]>0
    assert set(replicated["changed"])==set(edits[0]["layers"])
    assert replicated["trial"] == "m1_lag_stop"
    assert {key: row["columns"] for key, row in replicated["changed"].items()} == {
        "tfmr.layers.22.mlp.down_proj.weight": [1113],
        "tfmr.layers.24.mlp.down_proj.weight": [2205],
        "tfmr.layers.25.mlp.down_proj.weight": [1117, 1627, 2257],
    }
    request = read(NAMES[2], "matched_layers.json")
    control = read(NAMES[2], "control_metadata.json")
    assert request["layers"] == edits[0]["layers"]
    assert control["seed"] == 1337 and control["zero_gradient"]
    decoder = control["checkpoints"]["s3gen.safetensors"]
    assert not decoder["perturbed"] and decoder["sha256"] == replicated["unchanged_sha256"]["s3gen.safetensors"]
    for name, digest in edits[0]["immutable_sha256"].items():
        assert digest == replicated["unchanged_sha256"][name] == control["immutable_files"][name]["sha256"]
    assert edits[0]["layers"].keys()==edits[1]["layers"].keys()
    for k,a in edits[0]["layers"].items():
        b = edits[1]["layers"][k]
        assert a["file"]==b["file"] and a["changed_params"]==b["changed_params"]
        assert math.isclose(a["l2_norm"],b["l2_norm"],rel_tol=1e-5)
        matched = control["layers"][a["file"]][k]
        for field in ("l2_norm", "changed_params"):
            assert matched["target_"+field] == a[field]
            assert matched["achieved_"+field] == b[field]
    base = {r["id"]:r for r in map(json.loads,(ROOT/"m1_reference"/"per_utterance.jsonl").read_text().splitlines())}
    assert set(base)==set(prompts)
    for key, r in base.items():
        assert prompts[key]==r["text"]
    for name, arm in zip(NAMES, [base]+rows, strict=True):
        saved = read(name, "metrics.json")["per_utterance_metrics"]
        assert set(saved)==set(arm)
        for key, scores in saved.items():
            assert all(arm[key][k] == v for k,v in scores.items()), (name,key)
    return [base]+rows


def acoustic_summary(rows):
    lines = ["", "## Additional acoustic checks", "",
             "These are utterance-wide diagnostics from the harness. They also include vowels and "
             "consonants outside the targeted words. Counts sum across prompts. Other rows use the "
             "arithmetic mean of available measurements.", "",
             "| Group | Metric | Stage 0 | Final | Random |","|---|---|---:|---:|---:|"]
    for group in ("M1","R0"):
        arms = [[r for key,r in arm.items() if key.startswith(group)] for arm in rows]
        for key in ("m1_us_flap_count","m1_coronal_stop_count","m1_diphthong_count","m1_monophthong_eo_count",
                    "monophthong_steadiness","vowel_duration_ratio","retroflex_proxy_score",
                    "retroflex_burst_centroid_hz","retroflex_f3_f2_gap_hz","retroflex_burst_count",
                    "aspiration_proxy_score","aspiration_hf_energy_ratio","aspiration_vot_proxy_ms",
                    "syllable_count","voiced_nuclei_count","mean_syllable_dur_ms","peak_abs","rms",
                    "is_silent","is_clipped"):
            values = []
            for arm in arms:
                valid = [r[key] for r in arm if r.get(key) is not None]
                if key.endswith("_count") or key.startswith("is_"):
                    values.append(str(sum(valid)) if valid else "—")
                else:
                    values.append(fmt(statistics.mean(valid) if valid else None))
            lines.append("| "+" | ".join([group,key,*values])+" |")
        for phone in ("eɪ","e","eː","oʊ","o","oː","ɾ","t","ʈ","d","ɖ"):
            values = [str(sum(r["ctc_ipa_text"].split().count(phone) for r in arm)) for arm in arms]
            lines.append("| "+" | ".join([group,f"CTC /{phone}/ count",*values])+" |")
    return lines


def collect_audio():
    manifest = []
    for run, name in zip(NAMES,("base",*NAMES[1:])):
        folder = DEST/name
        folder.mkdir(parents=True,exist_ok=True)
        for key in IDS:
            src = ROOT/run/"wavs"/(key+".wav")
            dst = folder/src.name
            shutil.copyfile(src,dst)
            with wave.open(str(dst),"rb") as w:
                assert w.getframerate()==24000 and w.getnchannels()==1 and w.getnframes()>0
            digest = sha(dst)
            assert sha(src)==digest
            manifest.append(f"{digest}  {name}/{dst.name}")
    (DEST/"SHA256SUMS").write_text("\n".join(manifest)+"\n")


def english_means(docs):
    lines = ["## English prompts", "",
             "| Group | Checkpoint | WER | IPA PER | Diphthong rate | Tap rate | nPVI | Speaker cosine |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    fields = ("whisper_en_wer","ctc_ipa_per","m1_diphthong_rate","m1_us_flap_rate","npvi","speaker_cosine_sim")
    for key in ("M1_accent","R0_us_english_regression"):
        for label,doc in zip(("Stage 0","Final","Random"),docs,strict=True):
            group = doc["per_milestone"][key]
            data = [key[:2]+" ("+str(group["count"])+")",label]
            data.extend(fmt(group["means"][f]) for f in fields)
            lines.append("| "+" | ".join(data)+" |")
    lines.extend(["","Rates use only prompts with a valid denominator. Speaker cosine is relative to "
                  "the same prompt in Stage 0. The [word and pitch checks](DETAILS.md) show which "
                  "sounds changed, where labels went missing and what happened on six new sentences.", ""])
    return lines


def report():
    rows = validate()
    collect_audio()
    docs = [read(name,"metrics.json") for name in NAMES]
    versus = read("m1_final","vs_control.json")
    for doc in docs:
        assert doc["num_utterances"]==48 and doc["seed"]==1337 and doc["audio_prompt_path"] is None
        assert doc["bootstrap_B"]==2000 and doc["bootstrap_seed"]==42 and doc["official_wsp_compliant"]
        assert doc["prompts_path"].endswith("data/dev_prompts.jsonl")
    out = [*english_means(docs), "## Verified perturbation","", "| Tensor | Changed | L2 | Random L2 | L∞ | Random L∞ |",
           "|---|---:|---:|---:|---:|---:|"]
    edits = [read(name,"constraints.json") for name in NAMES[1:]]
    for key,v in edits[0]["layers"].items():
        if v["changed_params"]:
            ctrl = edits[1]["layers"][key]
            out.append(f"| `{v['file']} / {key}` | {v['changed_params']:,} | {v['l2_norm']:.9g} | "
                       f"{ctrl['l2_norm']:.9g} | {v['linf_norm']:.9g} | {ctrl['linf_norm']:.9g} |")
    out.extend(["",f"Overall {edits[0]['changed_param_count']:,} of {edits[0]['total_param_count']:,} "
                f"editable scalars changed. Total L2 {edits[0]['overall_l2_norm']:.12f} "
                f"and control L2 {edits[1]['overall_l2_norm']:.12f}. "
                "The [control metadata](../runs/m1_random_control/control_metadata.json) reports the "
                "per-layer floating-point error. Counts match exactly. The control randomizes the locations "
                "within each tensor as well as the directions.",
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
    out.extend(["","### Additional harness checks", "",
                "| Metric | Stage 0 | Final | Random |","|---|---:|---:|---:|"])
    for key in docs[0]["r0_vs_indian_separation"]:
        vals = [doc["r0_vs_indian_separation"][key] for doc in docs]
        out.append("| "+" | ".join([key,*[str(v) if isinstance(v,bool) else fmt(v) for v in vals]])+" |")
    out.extend(["","## Prompt checks","","Each cell lists Stage 0 / final / random.","",
                "| Prompt | English WER | Diphthong | Tap | nPVI | Speaker cosine |", "|---|---|---|---|---|---|"])
    for key in docs[0]["per_utterance_metrics"]:
        if not key.startswith(("R0","M1")):
            continue
        values = [d["per_utterance_metrics"][key] for d in docs]
        fields = ["whisper_en_wer","m1_diphthong_rate","m1_us_flap_rate","npvi","speaker_cosine_sim"]
        out.append("| "+key+" | "+" | ".join(" / ".join(fmt(r.get(f)) for r in values) for f in fields)+" |")
    out.extend(acoustic_summary(rows))
    out.extend(["", "## Evidence and reproduction", "",
        "The [standalone edit](../edits/m1_accent/apply_m1.py) uses the original English checkpoint. "
        "See the [worker instructions](../experiments/m1/README.md) and [experiment log](../EXPERIMENT_LOG.md).",
        "", "The [parameter report](../runs/m1_final/constraints.json), "
        "[script and immutable hashes](../runs/m1_final/audit.json), "
        "[independent reconstruction](../runs/m1_final/replication.json) and "
        "[random control report](../runs/m1_random_control/constraints.json) record what changed.",
        "", "Full metrics including per-arm intervals are in [Stage 0](../runs/stage0_base/metrics.json), "
        "[final](../runs/m1_final/metrics.json) and [random](../runs/m1_random_control/metrics.json). "
        "The [paired control comparison](../runs/m1_final/vs_control.json) uses the same bootstrap settings. "
        "The [audio checksums](SHA256SUMS) cover all 18 review files."])
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    body = report()
    notes = Path("experiments/m1/listening.md").read_text()
    (DEST/"SUMMARY.md").write_text(notes.rstrip()+"\n\n"+body)
