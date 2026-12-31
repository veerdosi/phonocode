"""Contrast BPE units for places, stops and vowel contexts, using the frozen vocabulary."""
import json
from tokenizers import Tokenizer


def main(backend,payload,out):
    enc = Tokenizer.from_file(str(backend.base_model_dir/"tokenizer.json"))
    words = """take late wait day afternoon paper train taking rain gate place snake pain station name
    say pay same grey made face may today clay stake great stay they way
    tech let wet debt pepper trend get bed met set test send rest said
    air fair care rare there hair pear bare wear
    open home code road low local go over close metro show slow coat stone
    door or store score more thought caught raw law core
    water bottle forty scattered city butter later better writing little hotter data
    tap tip top time town train take tea return attack fourteen stop store steam still
    Indian English Monday thirty quarter autumn Saturday vegetable market morning""".lower().split()
    info = {w:enc.encode(w).tokens for w in words}
    (out/"text_units.json").write_text(json.dumps({"tokens":info, "vocab":enc.get_vocab()}))
    return {"words":len(info)}
