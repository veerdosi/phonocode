"""Build a portable, offline, blinded packet from verified WAVs.

Run from the repo root after all three arms and both suites have landed.
Use --check to verify the key and the original hashes, including in a clean
checkout containing only the small set of review WAVs.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import struct
import wave

DEST = Path("m4_hg_review")
RUNS = Path("runs")
DEV = ("stage0_base", "m4_final", "m4_random_control")
CONFIRM = ("m4_unseen_base", "m4_unseen_final", "m4_unseen_random")
LIMITS = ("R0_01", "R0_03", "R0_06")
ARMS = ("Stage 0", "Weight edit", "Matched random")
TEMPLATE = Path(__file__).with_name("listen.html")
EVIDENCE = Path(__file__).with_name("evidence")
SOURCE_HASHES = EVIDENCE / "source_sha256.json"
DECODING = {"cfg_weight": .5, "exaggeration": .5, "temperature": .8,
            "repetition_penalty": 1.2, "min_p": .05, "top_p": 1.}
SEED = 315709


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, what):
    if not condition:
        raise ValueError(what)


def check_pair():
    """Independently check all official run metadata before packaging."""
    edit, control = [RUNS / name for name in DEV[1:]]
    pin = read(Path("config/model_pin.json"))["sha256"]
    a, b = [read(d / "audit.json") for d in (edit,control)]
    for folder, audit in [(edit,a),(control,b)]:
        report = read(folder / "constraints.json")
        require(report["passed"] and report["official_wsp_compliant"]
                and not report["violations"] and report["audio_prompt_path"] is None, folder)
        require(report["changed_param_count"] > 0 and report["edited_dir"].endswith("/"+folder.name), folder)
        changed = {k:v for k,v in report["layers"].items() if v["changed_params"]}
        require(audit["layers"] == changed, folder)
        require(digest(Path(audit["script"])) == audit["script_sha256"], "script digest")
        for f in pin:
            if f not in {v["file"] for v in changed.values()}:
                require(audit["sha256"][f] == pin[f], f)
    matched = read(control / "control_metadata.json")
    require(read(control / "matched_layers.json")["layers"] == a["layers"], "target metadata")
    require(b["control_for"] == edit.name and matched["seed"] == 1337 and matched["zero_gradient"], "control")
    require(a["layers"].keys() == b["layers"].keys(), "layer set")
    for k, v in a["layers"].items():
        other = b["layers"][k]
        require(v["changed_params"] == other["changed_params"]
                and math.isclose(v["l2_norm"], other["l2_norm"], rel_tol=1e-5), k)
        metadata = matched["layers"][v["file"]][k]
        for field in ("l2_norm","changed_params"):
            require(metadata["target_"+field] == v[field] and
                    metadata["achieved_"+field] == other[field], "control " + k)
    rebuild = read(edit / "replication.json")
    require(rebuild["matches_trial"] and rebuild["matches_rebuild"]
            and rebuild["sha256"] == a["sha256"], "replication")


def validate_runs(arms, rows, hashes, check):
    for arm, name in enumerate(arms):
        folder = RUNS / name
        metrics = read(folder / "metrics.json")
        require(metrics["exp_id"] == name and metrics["num_utterances"] == len(rows)
                and metrics["official_wsp_compliant"] and metrics["seed"] == 1337
                and metrics["audio_prompt_path"] is None and metrics["bootstrap_B"] == 2000
                and metrics["bootstrap_seed"] == 42, name)
        require(set(metrics["per_utterance_metrics"]) == set(rows), "prompt set")
        archive = name == "stage0_base"
        path = EVIDENCE/"stage0_scored.jsonl" if archive else folder/"per_utterance.jsonl"
        observed = list(map(json.loads, path.read_text().splitlines()))
        require([r["id"] for r in observed] == list(rows), "prompt order")
        if not check:
            hashes[name] = {}
        require(not check or set(hashes[name]) == set(rows), "source hash IDs")
        pairs = metrics["homograph_disambiguation"]["pairs"]
        votes = {v["id"]: v for p in pairs.values() for v in p["utterances"]}
        require(set(votes) == {k for k,v in rows.items() if v["homograph_pair"]}, "vote IDs")
        for r in observed:
            meta = r["synth_meta"]
            uid = r["id"]
            require(rows[uid]["text"] == r["text"] and meta["official_wsp_compliant"], uid)
            if archive:
                require(meta["source"] == "pre_synthesized", uid)
            else:
                require(meta["text"] == r["text"] and meta["decoding_kwargs"] == DECODING
                        and meta["seed"] == 1337 and meta["audio_prompt_path"] is None, uid)
            if arm:
                ckpt = read(RUNS/DEV[arm]/"constraints.json")["edited_dir"]
                require(meta["active_weights"] == ckpt, f"unexpected checkpoint {name}/{uid}")
                require(r["speaker_reference_mode"] == "per_utterance_base"
                        and r["speaker_embedder"] == "chatterbox_ve", uid)
            elif not archive:
                require(meta["active_weights"] == "base", name)
            src = folder / "wavs" / (uid+".wav")
            if not check or src.is_file():
                with wave.open(str(src), "rb") as f:
                    require(f.getframerate() == 24000 and f.getnchannels() == 1
                            and f.getsampwidth() == 2 and f.getnframes() > 0, src)
                    if not archive:
                        require(f.getnframes() == meta["num_samples"], src)
                if not check:
                    hashes[name][uid] = digest(src)
                require(hashes[name][uid] == digest(src), src)
            if uid in votes:
                v, h = votes[uid], r["homograph_result"]
                require(all(v[k] == h[k] for k in ("sense_lang","surface_form","ortho_vote","ipa_vote"))
                        and v["correct"] == h["homograph_correct"] == r["m4_homograph_acc"], uid)
            for field, value in metrics["per_utterance_metrics"][uid].items():
                require(value == r[field], f"metric {name}/{uid}/{field}")


def envelope(path, n=84):
    with wave.open(str(path), "rb") as f:
        require(f.getframerate() == 24000 and f.getnchannels() == 1 and f.getsampwidth() == 2, path)
        length = f.getnframes()
        data = f.readframes(length)
        require(len(data) == 2*length and length > n, path)
    samples = struct.unpack("<" + str(length) + "h",data)
    bins = []
    for i in range(n):
        segment = samples[length*i//n:length*(i+1)//n]
        bins.append((sum(a*a for a in segment)/len(segment))**.25)
    require(max(bins)>0, path)
    return [max(4, round(100*v/max(bins))) for v in bins]


def cases(hashes, check):
    from experiments.m4_hg.contexts import rows
    dev = {r["id"]:r for r in map(json.loads,Path("data/dev_prompts.jsonl").read_text().splitlines())}
    unseen = {r["id"]:r for r in rows("unseen")}
    require(len(dev) == 48 and len(unseen) == 12, "unexpected suite size")
    require(not ({r["text"] for r in dev.values()} & {r["text"] for r in unseen.values()}), "overlap")
    validate_runs(DEV, dev, hashes, check)
    validate_runs(CONFIRM, unseen, hashes, check)
    require(set(hashes) == set(DEV+CONFIRM), "source arms")
    focus = [r for k,r in dev.items() if r["homograph_pair"] or k in LIMITS]
    require(len(focus) == 11, "expected eight homographs and three regressions")
    return [(DEV,focus),(CONFIRM,list(unseen.values()))]


def assemble(check=False):
    check_pair()
    samples = DEST / "audio"
    if not check:
        samples.mkdir(exist_ok=True, parents=True)
    rng = random.Random(SEED)
    audio, questions, answers = {}, [], []
    # Counterbalance within each set. Shuffle independently of question order.
    hashes = read(SOURCE_HASHES) if check else {}
    for group, (arms, prompts) in enumerate(cases(hashes, check)):
        rng.shuffle(prompts)
        orders = list(itertools.permutations(range(3)))
        rng.shuffle(orders)
        orders = (orders * 2)[:len(prompts)]
        rng.shuffle(orders)
        for r, order in zip(prompts, orders, strict=True):
            code = f"{len(questions)+1:02d}"
            uid = r["id"]
            pair = r["homograph_pair"]
            item = dict(id=uid, group=group, text=r["text"],
                        target=pair["surface_form"] if pair else None, files=[])
            for letter, arm in zip("ABC", order, strict=True):
                src = RUNS / arms[arm] / "wavs" / (uid+".wav")
                dst = samples / f"{code}-{letter}.wav"
                if not check:
                    dst.write_bytes(src.read_bytes())
                require(hashes[arms[arm]][uid] == digest(dst), f"audio differs {dst}")
                relative = dst.relative_to(DEST).as_posix()
                audio[relative] = digest(dst)
                item["files"].append(dict(file=relative, peaks=envelope(dst)))
            answers.append([ARMS[a] for a in order])
            questions.append(item)
    require(len(audio)==69 and {p.name for p in samples.glob("*.wav")} ==
            {Path(p).name for p in audio}, "unexpected content")
    if not check:
        SOURCE_HASHES.write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")
    code = base64.b64encode(json.dumps(answers).encode()).decode()
    fingerprint = hashlib.sha256(json.dumps(audio, sort_keys=True).encode()).hexdigest()[:16]
    page = (TEMPLATE.read_text().replace("__REVIEW_ITEMS__", json.dumps(questions,ensure_ascii=False))
            .replace("__BLIND_KEY__",code).replace("__FINGERPRINT__",fingerprint))
    index = DEST / "index.html"
    if not check:
        index.write_text(page,encoding="utf-8")
    require(page == index.read_text(), "HTML or key changed")
    hashes = {"index.html":digest(index), **audio}
    manifest = "".join(f"{value}  {path}\n" for path,value in hashes.items())
    sha = DEST / "SHA256SUMS"
    if not check:
        sha.write_text(manifest)
    require(manifest == sha.read_text(), "manifest changed")
    print(f"Verified {len(questions)} prompts, {len(audio)} unaltered WAVs and the blind key")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    assemble(parser.parse_args().check)
