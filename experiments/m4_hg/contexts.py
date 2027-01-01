"""Keep custom contexts separate from the locked dev file. The reference is scoring-only."""
import json
from pathlib import Path

DEV = Path("data/dev_prompts.jsonl")
PAIRS = Path(__file__).with_name("contexts.json")


def rows(group):
    templates = {r["id"]: r for r in map(json.loads, DEV.read_text().splitlines())}
    pairs = json.loads(PAIRS.read_text())[group]
    for name, en, en_ref, hi, hi_ref in pairs:
        for suffix, sibling, source, text, ref in [
            ("E", "H", "M4_01", en, en_ref), ("H", "E", "M4_02", hi, hi_ref),
        ]:
            base = templates[source]
            hg = dict(base["homograph_pair"], pair_id=name, partner_id=name + sibling)
            yield dict(base, id=name + suffix, text=text, devanagari_ref=ref,
                       expected_ipa_targets=[hg["disambiguation_target"]["ipa"]],
                       homograph_pair=hg, listening_cue="Listen to the vowel and ending of main.")


def subset(out, group, ids=()):
    if group == "full":
        return DEV
    if group in ("screen", "unseen"):
        records = list(rows(group))
    elif group == "dev":
        records = [r for r in map(json.loads, DEV.read_text().splitlines()) if r["id"] in ids]
        if len(records) != len(ids):
            raise ValueError(ids)
    else:
        raise ValueError(group)
    if not records:
        raise ValueError("Empty subset")
    path = out / "subset.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    return path
