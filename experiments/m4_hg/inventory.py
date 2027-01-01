"""Inspect the resident monolingual model and its native text units."""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer


@torch.inference_mode()
def main(backend, payload, out):
    model = backend._runner.model
    t3 = model.t3
    enc = Tokenizer.from_file(str(backend.base_model_dir / "tokenizer.json"))
    words = ("main mine men meh menh mann mend me may man mein maine mane many them "
             "log low loaf lo rogue vogue logo pal pull pulse pelt pole dull gull "
             "sun soon son soup soot put full book hood look good push").split()
    data = [json.loads(line) for line in Path("data/dev_prompts.jsonl").read_text().splitlines()]
    vocab = {idx: tok for tok, idx in enc.get_vocab().items()}
    prompts = {}
    for row in data:
        if row["homograph_pair"]:
            ids = model.tokenizer.text_to_tokens(row["text"]).flatten().tolist()
            prompts[row["id"]] = [vocab[i] for i in ids]
    info = {
        "tokens": {w: enc.encode(w).tokens for w in words},
        "prompts": prompts,
        "hp": str(t3.hp), "cfg": str(t3.tfmr.config),
        "layer": str(t3.tfmr.layers[0]), "model": str(t3)[:3500],
        "vocab": vocab, "dtype": str(t3.text_emb.weight.dtype),
        "ctc": backend._build_asr_evaluator().ctc_ipa.processor.tokenizer.get_vocab(),
    }
    (out / "inventory.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    return {"word_count": len(words), "homographs": len(prompts)}
