"""Look for an existing stress contrast in the monolingual spelling table."""
import json

import torch
from torch.nn.functional import normalize
from tokenizers import Tokenizer

WEAK = ("a","an","and","as","at","the","of","or","for","from","to","with","in",
        "on","er","ed","ing","en","al","tion","ar","ent","es","le","able","ate")
STRONG = ("ay","way","ace","ake","ain","ee","oo","air","go","day","they","out","all","we","no")


@torch.inference_mode()
def main(backend,payload,out):
    w = backend._runner.model.t3.text_emb.weight.detach().double()
    vocab = Tokenizer.from_file(str(backend.base_model_dir/"tokenizer.json")).get_vocab()
    tokens = {v:k for k,v in vocab.items()}
    groups = []
    for t in vocab:
        if t.startswith("ˈ") and t[1:] in vocab and "ˌ"+t[1:] in vocab:
            ids = [vocab[tag+t[1:]] for tag in ("","ˌ","ˈ")]
            if w[ids].norm(dim=1).min()>.35:
                groups.append(ids)
    groups.sort()
    x = normalize(w)
    geo = x[torch.tensor(groups,device=w.device)]
    result = {"groups":[[tokens[i],a,b,c] for a,b,c in groups for i in [a]]}
    for label,delta in (("primary",geo[:,2]-geo[:,0]),
                        ("secondary",geo[:,1]-geo[:,0]),
                        ("contrast",geo[:,2]-geo[:,1])):
        y = normalize(delta)
        cos = y@y.T
        score = x @ normalize(delta.mean(0),dim=0)
        def table(names):
            return [[tokens[i],i,round(float(score[i]),3)] for i in names]
        result[label] = dict(agreement=float(cos.triu(1).sum()*2/(len(y)*(len(y)-1))),
            loo=[round(float(v),3) for v in ((cos.sum(1)-1)/(len(y)-1))],
            strong=table([vocab[k] for k in STRONG if k in vocab]),
            weak=table([vocab[k] for k in WEAK if k in vocab]),
            high=table(score[:255].topk(10).indices.tolist()),
            low=table((-score[:255]).topk(10).indices.tolist()))
    (out/"stress.json").write_text(json.dumps(result,ensure_ascii=False,indent=1))
    return {"triples":len(groups)}
