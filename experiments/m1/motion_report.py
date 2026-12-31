"""Compare only the same named vowels with valid tracks across arms."""
import argparse
import json
import statistics
from pathlib import Path


def compare(path, arms, detail=False):
    rows = json.loads(path.read_text())
    by_word = {}
    for r in rows:
        key = (r["family"],r["id"],r["word"])
        by_word.setdefault(key,{})[r["run"]] = r
    print("Order", *arms)
    for family in ("FACE","GOAT"):
        valid = []
        total = 0
        for (group,prompt,word),obs in by_word.items():
            if family != group:
                continue
            total += 1
            labels = "/".join(obs[n]["phone"] or "-" for n in arms)
            if not all(obs[n]["usable"] for n in arms):
                if detail:
                    print(prompt,word,labels,"missing or excluded")
                continue
            values = [[obs[n][str(k)]["movement_bark"] for n in arms] for k in (5000,5500)]
            valid.append(values)
            if detail:
                print(prompt,word,labels,*["/".join(f"{v:.2f}" for v in row) for row in values])
        print(family,"paired",len(valid),"/",total)
        if valid:
            for i,ceiling in enumerate((5000,5500)):
                data = [v[i] for v in valid]
                print(ceiling,"mean",*[round(statistics.mean(col),3) for col in zip(*data)],
                      "smaller than both",sum(v[1]<min(v[0],v[2]) for v in data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe")
    parser.add_argument("edit")
    parser.add_argument("--control")
    parser.add_argument("--detail",action="store_true")
    a = parser.parse_args()
    compare(Path("runs")/a.probe/"motion.json",
            ["stage0_base",a.edit,a.control or a.edit+"_random"],a.detail)
