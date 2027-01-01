"""Where can a T3 alignment head bind an orthographic key to a speech query?

These are read-only measurements, including both CFG branches. No hidden
states or token probabilities are changed in the live model.
"""
import torch

from experiments.m4_hg.features import (
    EN, HI, VOWEL, center, inputs, observations, project_off, replay,
)

CARRIERS = ("price", "dress", "front", "nasal", "decoy", "negative")
TARGETS = (*EN, *HI, "e1")
SOURCES = TARGETS + CARRIERS
BLOCKS = (8, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 24, 26)


def word_index(record):
    """Diagnostic alignment only. These indices never appear at inference."""
    bpe = record["bpe"]
    j = next(i for i in range(1,len(bpe)) if bpe[i-1:i+1] == ["m", "ain"])
    return record["begin"] + j


def unit(x, prototype):
    return x / (x @ prototype)


def text_key(x, obs, targets=TARGETS):
    """Coincidence of the spelling and preceding m in the prefill."""
    labels = {k: word_index(obs[k]) for k in targets}
    group = torch.stack([x[k][0, j] for k, j in labels.items()])
    mean = group.mean(0)
    negative = torch.cat([x[k][0,obs[k]["first"]:] for k in SOURCES])
    prefill = torch.cat([x[k][1] for k in SOURCES])
    texts = torch.cat([x[k][0,obs[k]["begin"]:obs[k]["first"]] for k in SOURCES])
    # The space and m span part of this lexical direction. Remove their
    # prototypes and the salient non-m instances of the same subword.
    others = [x[k][0,obs[k]["begin"] + i] for k in ("negative", "face", "price")
              for i, b in enumerate(obs[k]["bpe"])
              if b == "ain" and obs[k]["bpe"][i-1] != "m"]
    protect = [torch.stack([x[k][0, j+off] for k, j in labels.items()]).mean(0)
               for off in (-2,-1,1)]
    # Remove high energy directions of background speech, text and null.
    # No target coefficients, fitting or regression on a speech corpus.
    nuisance = []
    for data, d in ((negative,48), (prefill,48), (texts,32)):
        basis = torch.linalg.eigh(data.T @ data)[1][:,-d:].T
        nuisance.extend(basis.unbind())
    key = project_off(mean, protect + others + nuisance)
    return unit(key,mean)


def speech_query(raw, obs):
    """Context in the speech query, independently of the text-side key."""
    x = {k: raw[k][0, obs[k]["first"]:] for k in SOURCES}
    span = (-1,0,1)
    word = center(x, TARGETS, span)
    hi = center(x, HI, span)
    sound = torch.stack([x[k].mean(0) for k in SOURCES]).mean(0)
    negative = [sound, torch.stack([raw[k][1].mean(0) for k in SOURCES]).mean(0),
                torch.cat([raw[k][0,:obs[k]["first"]] for k in SOURCES]).mean(0)]
    negative.extend(center(x, TARGETS, (j,)) for j in (-4,-3,3,4))
    # English main, mine and m+other front-vowel contexts are separate
    # protectors. Exclude the fourth Hindi/English shared prefix from any
    # assumption that the preceding token alone disambiguates the word.
    english = [center(x, EN+("e1",), (j,)) for j in span]
    english.append(center(x, ("M4_01",), span))
    phonetic = [center(x, ("price", "decoy"), span), center(x, ("front","dress"), span)]
    sense = unit(project_off(hi, negative + english + phonetic), hi)
    timing = unit(project_off(word, negative + phonetic), word)
    return .65*sense + .35*timing


def summarize(x):
    return [round(float(a), 4) for a in x]


@torch.inference_mode()
def state_cache(t3, obs, layers):
    raw = {}
    for name, record in obs.items():
        acts, _ = replay(t3, inputs(record, t3.text_emb.weight.device), layers, "value")
        raw[name] = {i: value.double() for i, value in acts.items()}
    return raw


def score_keys(raw, obs, k, q):
    result = {}
    for name, z in raw.items():
        s = z @ k
        u = z @ q
        marker = word_index(obs[name]) if name in (*TARGETS,"S1E","S1H","S2E","S2H") else None
        key = 0.0
        if marker is not None:
            key = s[0,marker].item()
            s[0,marker] = 0
        signal = []
        if name in VOWEL:
            t = obs[name]["first"] + VOWEL[name]
            signal = u[0,t-2:t+4].tolist()
            if marker is not None:
                u[0,t-2:t+4] = 0
        result[name] = dict(key=round(key,3), other_key=summarize([s.abs().max(),s.square().mean().sqrt()]),
                            query=summarize(signal), other_query=summarize([u.max(),u.min()]))
    return result


@torch.inference_mode()
def main(backend,payload,out):
    import json
    t3 = backend._runner.model.t3
    obs = observations()
    acts = state_cache(t3, obs, BLOCKS)
    results = {}
    for i in BLOCKS:
        raw = {n: a[i] for n,a in acts.items()}
        k = text_key(raw,obs)
        q = speech_query(raw,obs)
        results[i] = {"norms":summarize([k.norm(),q.norm()]), "samples":score_keys(raw,obs,k,q)}
    (out/"keys.json").write_text(json.dumps(results))
    return {"layers":list(BLOCKS)}
