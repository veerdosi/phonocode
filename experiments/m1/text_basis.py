"""Analyze the projection of native vowel contrasts onto English spelling units."""
import json
import torch
from torch.nn.functional import normalize
from tokenizers import Tokenizer

FRONT = ("ay","ain","ake","ate","ace","way","ak","ation","they")
BACK = ("go","so","no","ow","ome","over","lo","ro","op","mo","bo","know")


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model.t3
    vocab = Tokenizer.from_file(str(backend.base_model_dir/"tokenizer.json")).get_vocab()
    v = {i:k for k,i in vocab.items()}
    x = model.text_emb.weight.detach().double()
    n = normalize(x[:255])
    stats = {}
    for name,indices in {
        "face":(651,664,665), "dress":(436,666,667), "fleece":(646,660,661),
        "goat":(652,677,678), "thought":(649,672,673), "long_o":(650,),
        "rhotic_o":(674,675,676), "nurse":(648,683,684), "kit":(451,662,663)
    }.items():
        w = x[list(indices)]
        axis = normalize(w.mean(0),dim=0)
        scores = n@axis
        stats[name] = {"norm":w.norm(dim=1).tolist(), "agreement":(normalize(w)@normalize(w).T).tolist(),
                       "top":[[v[i],float(scores[i])] for i in scores.topk(12).indices.tolist()],
                       "target":{k:float(scores[vocab[k]]) for k in FRONT+BACK if k in vocab}}
    (out/"text_basis.json").write_text(json.dumps(stats,ensure_ascii=False))
    return {"contrasts":len(stats)}
