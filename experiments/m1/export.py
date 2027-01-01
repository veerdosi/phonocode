"""Extract small diagnostic constants from synced probe reports, or verify them."""
import argparse
import json
from pathlib import Path

FOLDER = Path(__file__).parent


def load(run, name):
    return json.loads((Path("runs")/("m1_"+run)/(name+".json")).read_text())


def artifacts():
    trace = load("trace_aligned","trace")
    yield "anchors", {k:{field:r[field] for field in ("text","duration","phones","tokens","mean_logp","max_lens_error")}
                      for k,r in trace.items()}
    yield "flow_axes", {k:{f:r[f] for f in ("axis","key")} for k,r in load("flow_axis","axis").items()}
    yield "flat_axes", {k:{f:[round(v,10) for v in r[f]] for f in ("key","transfer")}
                         for k,r in load("flat","flat").items()}
    yield "closure_rows", {k:r["rows"] for k,r in load("closure","closure").items()}
    yield "values", load("flow_values","values")
    yield "subspaces", load("subspaces","subspaces")
    yield "vowel_keys", load("phases","vowel_keys")
    yield "guards", load("gate_axes","guards")
    yield "acoustic_axes", load("acoustic_all","acoustic_axes")
    key = load("tap_key","tap_key")["guarded"]
    yield "tap_axis", {"stops":key["stops"],"axis":[round(v,11) for v in key["axis"]]}
    result = {}
    for label,row in load("pivot_guard","pivot").items():
        result[label] = {field:row[field] for field in ("steady","close")}
        for source in ("activation","readout"):
            result[label][source] = [round(v,11) for v in row[source]["axis"]]
    yield "pivots", result
    yield "ipa_vocabulary", load("focus_base", "focus")["vocabulary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    for k, obj in artifacts():
        path = FOLDER/(k+".json")
        if args.write:
            path.write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
        else:
            assert json.loads(path.read_text()) == obj, k
            print("verified",path)


if __name__=="__main__":
    main()
