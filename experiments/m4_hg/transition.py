"""Test whether early, time-resolved acoustic transport can erase a glide.

Only two short native /mai+n/ spans and English vowel sound landmarks
determine the write. No text enters the acoustic decoder.
"""
import torch
import torch.nn.functional as F

from experiments.m4_hg.features import VOWEL, project_off
from experiments.m4_hg.flow import layers
from experiments.m4_hg.segments import BACKGROUND, FOCUS
from experiments.m4_hg.trace import CACHE


@torch.inference_mode()
def build(backend,cfg):
    k = "encoders.1"
    ff = layers(backend._runner.model)[k].feed_forward
    cache = torch.load(CACHE/"m4_flow_extra"/(k+".pt"),weights_only=True,map_location="cpu")
    x = {n:r["input"].double() for n,r in cache.items()}
    x["prompt"] = cache["face"]["prompt"].double()
    control = (*BACKGROUND, "e4","e5","h4","h5","h6","prompt")
    aligned = cfg["kind"] == "ahead"
    # A repeated speech code has its strongest influence one frame earlier
    # in the residual. Its second strongest is two frames earlier.
    window = range(-2,5) if aligned else range(5)
    spans = [(n,VOWEL[n]+j) for n in FOCUS for j in window]
    pos = torch.stack([x[n][i] for n,i in spans])
    bg = torch.cat([v[[i for i in range(len(v)) if (n,i) not in spans]]
                    for n,v in x.items() if n in control])
    center = bg.mean(0)
    dif = bg-center
    modes = torch.linalg.eigh(dif.T @ dif)[1][:,-64:].T
    b = project_off(center, list(modes)+list(pos-center))
    b /= b@center
    w1, w2 = (w.weight.cpu().double() for w in (ff.w_1,ff.w_2))
    b1, b2 = (w.bias.cpu().double() for w in (ff.w_1,ff.w_2))
    def hidden(y):
        return F.silu(F.linear(y,w1,b1))
    def after(name,i):
        return cache[name]["residual"][i].double() + F.linear(hidden(x[name][i]),w2,b2)

    # Keep the transition from /m/ and progressively remove the closure.
    # Alternate two pre-nasal DRESS exemplars to preserve vowel progression.
    targets = [after("nasal",9), after("nasal",10), after("front",11),
               after("nasal",11), .7*after("front",12)+.3*after("end",6)]
    if aligned:
        # Stretch the natural trajectory through the DRESS vowel up to its
        # pre-nasal transition and blend with the open English interjection.
        # Leave the following word's coarticulation in place at the boundary.
        targets = []
        for i,j in enumerate([7,8,9,9.5,10,10.5,11]):
            u = int(j)
            nasal = (1-j+u)*after("nasal",u) + (j-u)*after("nasal",u+1)
            targets.append(.65*nasal + .35*after("end",3+i))
    val = w2.norm(dim=0)
    strength = hidden(bg)
    cost = [val*strength.square().mean(0).sqrt(),val*strength.abs().amax(0),val*w1.norm(dim=1)]
    idx = sum(e/e.median() for e in cost).argsort()[:len(pos)].tolist()
    gate,write = [],[]
    for j, ((name,t),p) in enumerate(zip(spans,pos)):
        # An acoustic prototype must win against its neighbors and against
        # confusable English mine examples, including the new e5 negative.
        others = [a for i,a in enumerate(pos) if i!=j]
        protect = [center,*others,*list(modes[-8:])]
        q = project_off(p,protect)
        q /= q@p
        distractors = bg[(bg@q)>.45]
        q = project_off(p,protect+list(distractors))
        q /= q@p
        row = 24.*(q-.70*b)-b1[idx[j]]*b
        gate.append(row)
        target = targets[j%len(targets)]
        diff = target-after(name,t)
        if aligned and t == VOWEL[name]+4:
            diff = .5*diff
        write.append(diff/F.silu(row@p+b1[idx[j]]))
    gate, write = torch.stack(gate),torch.stack(write,dim=1)
    signals = {}
    for n,z in x.items():
        y = F.silu(z@gate.T+b1[idx])/7.2
        t = VOWEL.get(n,-100)
        start = t+window.start
        on = y[start:t+5] if t>0 else y[:0]
        off = torch.cat([y[:start],y[t+5:]]) if t>0 else y
        signals[n] = [round(float(on.max()),3) if len(on) else None, round(float(off.abs().max()),3)]
    prefix = f"flow.encoder.{k}.feed_forward."
    edits = [(prefix+"w_1.weight",0,idx,gate),(prefix+"w_2.weight",1,idx,write)]
    return {"s3gen.safetensors":edits}, {"layer":k,"units":idx,"response":signals}
