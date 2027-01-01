"""Build the local word-level and transfer appendix from three-arm measurements."""
import json
from pathlib import Path
import statistics

ROOT = Path("runs")
ARMS = ("stage0_base","m1_final","m1_random_control")
LABELS = ("Base","Final","Random")


def number(x):
    return "—" if x is None else f"{x:.3f}"


def movement(rows):
    groups = {}
    for r in rows:
        key = r["family"],r["id"],r["word"]
        groups.setdefault(key,{})[r["run"]] = r
    lines = ["## Vowel trajectories","",
        "Each cell shows the CTC vowel and the F1/F2 movement in Bark at Praat ceilings of 5,000 and 5,500 Hz. "
        "Lower values mean less movement. Smaller movement can also reflect a short or incorrectly placed vowel. "
        "The estimates start at the aligned CTC peak and end after 65% of the time to the next phone, capped at 70 ms. "
        "Very short segments, missing labels, substitutions outside the vowel family and invalid formant tracks "
        "are excluded from paired averages and marked with a dash. A large discrepancy between ceilings signals an unstable track.",
        "", "The named words exclude unrelated vowels in words such as “forty” and “store” that can affect the overall rate. "
        "The same word and both ceilings must be available across all three recordings to count in the average."]
    for family in ("FACE","GOAT"):
        lines.extend(["",f"### {family}","","| Prompt | Word | Base | Final | Random |",
                      "|---|---|---:|---:|---:|"])
        pairs = {"M1":[], "R0":[]}
        counts = {"M1":0, "R0":0}
        for (group,key,word),obs in sorted(groups.items()):
            if group!=family:
                continue
            prefix = key[:2]
            counts[prefix] += 1
            assert set(obs)==set(ARMS)
            values = []
            measures = []
            for name in ARMS:
                r = obs[name]
                phone = r["phone"] or "—"
                v = "—"
                if r["usable"]:
                    estimate = [r[ceiling]["movement_bark"] for ceiling in ("5000","5500")]
                    measures.append(estimate)
                    v = " / ".join(map(number,estimate))
                values.append(phone+" · "+v)
            if len(measures)==3:
                pairs[prefix].append(measures)
            lines.append("| "+" | ".join([key,word,*values])+" |")
        for prefix,matched in pairs.items():
            if not matched:
                continue
            overall = [" / ".join(number(statistics.mean(x)) for x in zip(*arm))
                       for arm in zip(*matched)]
            lines.append(f"| **{prefix} mean** | **{len(matched)} of {counts[prefix]}** | "+" | ".join(overall)+" |")
    return lines


def envelope(rows):
    lines = ["## Level-normalized spectral movement", "",
        "This secondary check uses the same CTC landmarks as the formant measurements. It compares "
        "40 ms Hann windows using smoothed spectral bands spaced half a Bark apart. Subtracting the "
        "mean log energy across bands removes a uniform change in volume. The values below are RMS "
        "changes in the envelope in dB. The measurement requires a labeled vowel of the same family, "
        "a gap of at least 25 ms and a normalized periodicity peak of at least .35 in both windows. "
        "Only complete triplets enter the means. A smaller change may indicate a steadier vowel, "
        "but can also result from changed timing or coarticulation.", "",
        "| Family | Group | Usable | Base | Final | Random | Words contributing to mean |",
        "|---|---|---:|---:|---:|---:|---|"]
    indexed = {}
    for r in rows:
        key = r["family"], r["id"], r["word"]
        indexed.setdefault(key,{})[r["run"]] = r["measurement"]
    for family in ("FACE","GOAT"):
        for prefix in ("M1","R0"):
            items = [(i,w,x) for (f,i,w),x in indexed.items() if f==family and i.startswith(prefix)]
            assert all(set(x)==set(ARMS) for _,_,x in items)
            valid = [(i,w,x) for i,w,x in items if all(v and v["voiced"] for v in x.values())]
            values = [number(statistics.mean(x[arm]["change_db"] for _,_,x in valid)) if valid else "—"
                      for arm in ARMS]
            names = ", ".join(f"{i} {w}" for i,w,_ in valid)
            lines.append("| "+" | ".join([family,prefix,f"{len(valid)} of {len(items)}",*values,names])+" |")
    return lines


def consonants(doc):
    lines = ["## Original tap positions","",
        "Each cell shows the decoded phone followed by a release lag estimate in ms and a burst centroid in Hz. "
        "The lag estimates the return of low-frequency energy near the aligned consonant. The centroid is measured "
        "between 1.5 and 7.5 kHz. Values are omitted if the burst or closure is too weak. These measures can support "
        "a change from a tap to a stop. Neither establishes tongue position.","",
        "| Prompt | Word | Base | Final | Random |", "|---|---|---:|---:|---:|"]
    assert set(doc)==set(ARMS)
    for key in doc[ARMS[0]]:
        for rows in zip(*(doc[name][key] for name in ARMS),strict=True):
            word = rows[0]["word"]
            assert all(r["word"]==word for r in rows)
            def cell(r):
                values = (str(r.get("lag_ms","—"))+" / "+str(r["centroid_hz"])
                          if r["release"] else "—")
                return (r["phone"] or "—")+" · "+values
            lines.append("| "+" | ".join([key,word,*map(cell,rows)])+" |")
    lines.extend(["", "Each item in this table was a tap in Stage 0. The counts below follow those "
                  "same events, including alignments that no longer yield a coronal. A stop label and "
                  "a burst together provide stronger evidence of a release than either check alone.", "",
                  "| Group | Arm | Events | Taps | t / ʈ | d / ɖ | Other or missing | Stops with burst |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    screen = {"M1_03", "M1_04", "M1_08", "M1_09", "M1_10"}
    scopes = {"M1 stop screen": screen,
              "M1 all": {k for k in doc[ARMS[0]] if k.startswith("M1_")},
              "R0 all": {k for k in doc[ARMS[0]] if k.startswith("R0_")}}
    for group, ids in scopes.items():
        for arm, label in zip(ARMS, LABELS, strict=True):
            items = [r for key in ids for r in doc[arm][key]]
            taps = sum(r["phone"] == "ɾ" for r in items)
            voiceless = sum(r["phone"] in ("t", "ʈ") for r in items)
            voiced = sum(r["phone"] in ("d", "ɖ") for r in items)
            other = len(items) - taps - voiceless - voiced
            releases = sum(r["release"] and r["phone"] in ("t", "ʈ", "d", "ɖ") for r in items)
            if arm == ARMS[0]:
                assert taps == len(items)
            counts = (len(items), taps, voiceless, voiced, other, releases)
            lines.append("| " + " | ".join([group, label, *map(str, counts)]) + " |")
    lines.extend(["", "The original stop screen includes M1_03, M1_04, M1_08, M1_09 and M1_10. "
                  "The M1 total includes those events and the taps in “right” and “robotics”. "
                  "Voicing and phone labels come from the IPA recognizer. The burst check requires "
                  "a high-frequency energy increase of at least 9 dB and an energy dip of at least 10 dB."])
    return lines


def prosody(doc):
    lines = ["## Pitch and pace", "",
             "Each row averages the same prompts with an available pitch track in all three arms. "
             "Praat autocorrelation uses 10 ms hops and a 70–350 Hz range. Span is the difference "
             "between the 90th and 10th percentiles of voiced pitch in semitones. End movement compares "
             "the last 100 ms of voiced frames with 100 ms beginning 300 ms from the end. "
             "Negative values indicate a fall. These measurements check for flattening and speed changes. "
             "They do not assign an accent.", "",
             "| Group | Arm | Pairs | Pitch (Hz) | Span (st) | End (st) | Voiced fraction | Duration (s) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    assert set(doc) == set(ARMS)
    for group,n in (("M1",10),("R0",6)):
        ids = [f"{group}_{i:02}" for i in range(1,n+1)]
        matched = [k for k in ids if all(doc[a][k] for a in ARMS)]
        for arm,label in zip(ARMS,LABELS,strict=True):
            cells = [group,label,str(len(matched))]
            for key in ("median_hz","span_st","end_st","voiced_fraction","duration_s"):
                cells.append(number(statistics.mean(doc[arm][k][key] for k in matched)) if matched else "—")
            lines.append("| "+" | ".join(cells)+" |")
    return lines


def transfer():
    root = ROOT/"m1_transfer"
    ids = [f"X_{i:02}" for i in range(1,7)]
    lines = ["## Six additional English sentences","",
             "These sentences were reserved before checkpoint selection. The three arms use exactly the same "
             "sentences and locked generation settings. Scores are separate from the official 48 prompts. "
             "The IPA targets are sparse phonetic landmarks, so PER here is descriptive.","",
             "| ID | Condition | WER | PER | Diphthong | Flap | nPVI | Speaker |","|---|---|---:|---:|---:|---:|---:|---:|"]
    fields = ("whisper_en_wer","ctc_ipa_per","m1_diphthong_rate","m1_us_flap_rate","npvi","speaker_cosine_sim")
    meta = []
    for arm in ("base",*ARMS[1:]):
        d = {r["id"]:r for r in map(json.loads,(root/arm/"per_utterance.jsonl").read_text().splitlines())}
        assert list(d)==ids
        for key,r in d.items():
            s = r["synth_meta"]
            assert s["seed"]==1337 and s["audio_prompt_path"] is None and s["official_wsp_compliant"]
            assert (root/arm/"wavs"/(key+".wav")).stat().st_size>44
            if arm!="base":
                assert r["speaker_reference_mode"]=="per_utterance_base"
                assert Path(s["active_weights"]).name==arm
        meta.append(d)
    for key in ["Mean",*ids]:
        for label,doc in zip(LABELS,meta,strict=True):
            values = []
            for field in fields:
                if key=="Mean":
                    valid = [r[field] for r in doc.values() if r.get(field) is not None]
                    value = statistics.mean(valid) if valid else None
                else:
                    value = doc[key].get(field)
                values.append(number(value))
            lines.append("| "+" | ".join([key,label,*values])+" |")
    lines.extend(["","| ID | Sentence |","|---|---|"])
    for key in ids:
        assert len({doc[key]["text"] for doc in meta})==1
        lines.append(f"| {key} | {meta[0][key]['text']} |")
    return lines


def main():
    lines = ["# M1 word checks and transfer","",
             "These checks supplement the [locked evaluation](SUMMARY.md). They do not alter the scores. "
             "All time measurements use the original 24 kHz WAVs.",""]
    lines.extend(movement(json.loads((ROOT/"m1_final"/"motion.json").read_text())))
    lines.extend(["",*envelope(json.loads((ROOT/"m1_final"/"envelope.json").read_text()))])
    lines.extend(["",*consonants(json.loads((ROOT/"m1_final"/"bursts.json").read_text()))])
    lines.extend(["",*prosody(json.loads((ROOT/"m1_final"/"prosody.json").read_text()))])
    lines.extend(["",*transfer()])
    Path("m1_review/DETAILS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
