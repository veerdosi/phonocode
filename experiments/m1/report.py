"""Compact review of checked runs. Uses only local synced outputs."""
import json
import sys
from pathlib import Path


def read(name):
    root = Path("runs")/name
    metrics = json.loads((root/"metrics.json").read_text())
    rows = {row["id"]:row for row in map(json.loads,(root/"per_utterance.jsonl").read_text().splitlines())}
    print(name)
    if (root/"audit.json").exists():
        a = json.loads((root/"audit.json").read_text())
        print(a["config"],[(k,v["changed_params"],round(v["l2_norm"],5)) for k,v in a["layers"].items()])
    for key, row in rows.items():
        if not key.startswith(("M1","R0")):
            continue
        fields = ["whisper_en_wer","ctc_ipa_per","speaker_cosine_sim","duration_sec","npvi",
                  "m1_diphthong_rate","m1_us_flap_rate"]
        print(key,*(f"{row[f]:.3f}" if row[f] is not None else "-" for f in fields),
              row["ctc_ipa_text"].replace(" ",""),row["whisper_v3_en_text"] if row["whisper_en_wer"] else "")
    for ms, section in metrics["per_milestone"].items():
        if ms.startswith(("M1","R0")):
            print(ms,*[round(section["means"][f],4) if section["means"][f] is not None else "-" for f in fields])


if __name__ == "__main__":
    for run in sys.argv[1:]:
        read(run)
