"""Native speech-code geometry at the vowel boundary, for calibrated static edits."""
import json

import torch
import torch.nn.functional as F

from experiments.m4_hg.features import VOWEL, inputs, observations, replay

# CTC and listening-checked vowel events in "Many men", "Ten men", "meh",
# "Please say men", and "again". No speech token is replaced at inference.
FRONT = (815, 839, 737, 2192, 2369, 2195, 5, 911, 4463, 734, 5108)
PRICE = (1949, 5834, 4136, 3404, 4133)
FACE = (332, 2699, 2780, 251, 611, 89, 4967)
NASAL = (2373, 2374, 1499, 1476, 5934, 6016, 1563)


def direction(t3):
    w = t3.speech_head.weight.double()
    scale = t3.tfmr.norm.weight.double()
    center = lambda ids: w[list(ids)].mean(0)
    delta = center(FRONT) - .60*center(PRICE) - .20*center(FACE) - .20*center(NASAL)
    return F.normalize(delta*scale, dim=0)


@torch.inference_mode()
def main(backend, payload, out):
    t3 = backend._runner.model.t3
    d = direction(t3)
    margin = (t3.speech_head.weight.double()*t3.tfmr.norm.weight.double()) @ d
    groups = {"front":FRONT,"price":PRICE,"face":FACE,"nasal":NASAL}
    result = {"readout":{group:[round(y,3) for y in margin[list(codes)].tolist()]
                         for group,codes in groups.items()}, "rows":{}}
    for k, record in observations().items():
        if k not in VOWEL:
            continue
        loc = VOWEL[k]
        x = inputs(record,backend.device)
        _, h = replay(t3, x, [29])
        # Layer 29 output is returned post-norm, so measure the pre-normalized
        # final residual separately from the input of the speech readout.
        raw = []
        def read(_m,args,_res):
            raw.append(args[0].detach().clone())
        handle = t3.tfmr.norm.register_forward_hook(read)
        try:
            y = t3.tfmr(inputs_embeds=x,use_cache=False)
        finally:
            handle.remove()
        sl = slice(record["first"]+loc-2,record["first"]+loc+4)
        logits = t3.speech_head(y.last_hidden_state[:,sl])
        cfg = 1.5 * logits[0] - .5 * logits[1]
        peak = cfg[:,:6561].amax(1)
        scale = 1.5/raw[0][0,sl].square().mean(-1).sqrt()
        rows = []
        for i,row in enumerate(cfg):
            code = record["codes"][loc+i-2]
            top = int(row[:6561].argmax())
            front = FRONT[int(row[list(FRONT)].argmax())]
            gap = float(peak[i]-row[front])
            read = float(scale[i]*(margin[front]-margin[top]))
            rows.append({"code":code, "top":top, "front":front,"gap":round(gap,2),
                         "margin_per_unit":round(read,3),
                         "needed":round((gap+1.) / read,2) if read>0 else None,
                         "best":row.topk(6).indices.tolist()})
        result["rows"][k]=rows
    (out/"logits.json").write_text(json.dumps(result))
    return {"examples":len(result["rows"])}
