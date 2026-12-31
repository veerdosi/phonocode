"""Measure geometry of native monolingual text rows. No modification to inputs."""
import json

import torch
from torch.nn.functional import normalize
from tokenizers import Tokenizer


@torch.inference_mode()
def main(backend, payload, out):
    w = backend._runner.model.t3.text_emb.weight.detach().double()
    vocab = Tokenizer.from_file(str(backend.base_model_dir/"tokenizer.json")).get_vocab()
    words = {i:k for k,i in vocab.items()}
    norms = w.norm(dim=-1)
    cosine = normalize(w) @ normalize(w).T
    measures = {}
    for i in [2,7,14,18,28,33,48,57,69,88,89,99,119,129,137,161,180,186,213,238,245,253,
              399,402,409,425,426,429,431,434,435,436,451,466,471,481,484,553,601,602,
              645,646,647,648,649,650,651,652,664,666,675,677,693,695]:
        ids = cosine[i].topk(10).indices.tolist()[1:]
        measures[words[i]] = [round(float(norms[i]),4),[[words[j],round(float(cosine[i,j]),3)] for j in ids]]
    for a,b in ((651,650),(651,436),(652,650),(664,666),(677,649),(481,33),(471,33)):
        v = normalize(w[b]-w[a],dim=0)
        score = normalize(w[:255]) @ v
        measures[f"{a}-{b}"] = [[words[j],round(float(score[j]),3)] for j in score.topk(10).indices.tolist()]
    (out/"native.json").write_text(json.dumps(measures,ensure_ascii=False))
    return {"rows":len(measures)}
