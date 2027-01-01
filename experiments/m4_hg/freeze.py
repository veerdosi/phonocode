"""Embed the audited float32 slices as round-trippable decimals in the CLI."""
import argparse
import json
from pathlib import Path
import struct

SCRIPT = Path("edits/m4_homographs/apply_m4_hg.py")
BEGIN, END = "# BEGIN FROZEN SLICES\n", "# END FROZEN SLICES\n"


def decimal(f):
    value = format(f,".9g")
    if struct.pack("<f",float(value)) != struct.pack("<f",f):
        raise ValueError("Lossy float conversion")
    return value


def render(spec):
    lines = [f'TRIAL = {spec["checkpoint"]!r}',f'CHANGED = {spec["changes"]}']
    for key,label in (("pin","PIN"),("sha256","RESULT")):
        lines.append(f"{label} = "+json.dumps(spec[key],indent=4))
    lines.extend(["# Matrix name, row (0) or column (1) axis, ordered indices, and",
                  "# replacement vectors in that order. Each line holds eight scalars.",
                  "SLICES = {"])
    for f in sorted({v["file"] for v in spec["rows"]}):
        lines.append(f"    {f!r}: {{")
        for v in spec["rows"]:
            if v["file"]!=f:
                continue
            lines.append(f'        {v["name"]!r}: ({v["axis"]}, {v["indexes"]}, """')
            for vector in v["vectors"]:
                if len(vector) not in (512,1024):
                    raise ValueError("Unexpected dimension")
                for i in range(0,len(vector),8):
                    lines.append(" ".join(decimal(z) for z in vector[i:i+8]))
            lines.append('"""),')
        lines.append("    },")
    return "\n".join(lines+["}",""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = json.loads(args.export.read_text())
    audit = json.loads((Path("runs")/data["checkpoint"]/"audit.json").read_text())
    if data["sha256"]!=audit["sha256"] or data["pin"]!=json.loads(Path("config/model_pin.json").read_text())["sha256"]:
        raise ValueError("Export inconsistent with selected checkpoint")
    text = SCRIPT.read_text()
    prefix, rest = text.split(BEGIN)
    _,suffix = rest.split(END)
    result = prefix + BEGIN + render(data) + END + suffix
    if args.check:
        if result != text:
            raise ValueError("CLI differs from audited rows")
    else:
        SCRIPT.write_text(result)


if __name__=="__main__":
    main()
