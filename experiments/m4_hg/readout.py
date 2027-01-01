"""Which native speech-code choices retain left and right context at readout?"""
import json

import torch

from experiments.m4_hg.attention import SOURCES, TARGETS
from experiments.m4_hg.features import EN, HI, VOWEL, center, inputs, observations, project_off


@torch.inference_mode()
def states(t3, obs):
    states = {}
    for n,row in obs.items():
        x = inputs(row, t3.speech_emb.weight.device)
        h = t3.tfmr(inputs_embeds=x,use_cache=False).last_hidden_state[:,row["first"]:]
        states[n] = (1.5*h[0]-.5*h[1]).double()
    return states


def read_key(x, span):
    positive = center(x,HI,span)
    shared = center(x,TARGETS,span)
    bg = torch.cat([x[n] for n in SOURCES])
    b = bg.mean(0)
    guard = [b]
    for names in (("price","decoy"), ("front","dress"),("M4_01",),("face","eng")):
        guard.append(center(x,names,span))
    guard += [center(x,TARGETS,(p,)) for p in (-4,-3,5,6)]
    lexical = project_off(shared,guard)
    sense = project_off(positive,guard+[center(x,EN+("e1",),(p,)) for p in span])
    return .7*sense/(sense@positive) + .3*lexical/(lexical@shared), b/(b@positive)


def nearby(x,obs,weights):
    logits = x @ weights[:6561].T
    codes = obs["codes"]
    t = VOWEL[obs["name"]]
    result = []
    for i in range(t-1,t+6):
        vals,ids = logits[i].topk(12)
        result.append({"frame":i, "emitted":codes[i], "max":round(float(vals[0]),2),
                       "top":ids.tolist(), "drop":[round(v,2) for v in (vals[0]-vals).tolist()]})
    return result


@torch.inference_mode()
def main(backend,payload,out):
    model = backend._runner.model
    t3 = model.t3
    obs = observations()
    x = states(t3,obs)
    w = t3.speech_head.weight.double()
    flow = model.s3gen.flow.input_embedding.weight.double()
    result = {"shapes":[list(a.shape) for a in (w, t3.speech_emb.weight,flow)],
              "norms":{}, "signals":{}, "logits":{}}
    for label, weight in (("head",w),("history",t3.speech_emb.weight),("flow",flow)):
        norms = weight[:6561].double().norm(dim=1)
        result["norms"][label] = [float(norms.min()),float(norms.median()),float(norms.max()),
                                  norms.argsort()[:12].tolist()]
    for n,v in x.items():
        if n in VOWEL:
            result["logits"][n] = nearby(v,dict(obs[n],name=n),w)
    for span in ((0,),(-1,0,1),(0,1,2,3,4)):
        q,b = read_key(x,span)
        info = {}
        for n,v in x.items():
            z = v@q - .55*(v@b-1)
            m = []
            if n in VOWEL:
                t = VOWEL[n]
                m = [round(f,2) for f in z[t-2:t+7].tolist()]
                if n in TARGETS or n.startswith("S"):
                    z[t-2:t+7] = 0
            info[n] = [m,round(float(z.max()),2),int(z.argmax())]
        result["signals"][len(span)] = info
    (out/"readout.json").write_text(json.dumps(result))
    return {"examples":len(x)}
