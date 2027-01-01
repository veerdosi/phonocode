"""Static dual rendering in T3's speech tables and S3Gen's code table."""
import torch

from experiments.m4_hg.aliases import CARRIERS, GROUPS, observations, states
from experiments.m4_hg.support import support


def choose_slots(model, obs, source):
    # Low history norm is only a proxy for sparse use. Avoid every calibration
    # code, all source and target sounds, and the built-in prompt explicitly.
    blocked = set(model.conds.gen["prompt_token"].flatten().tolist())
    blocked.update(source)
    blocked.update((839,737,2192,2369,2195,5,911,4463,2276))
    for n in CARRIERS:
        blocked.update(obs[n]["codes"])
    hist = model.t3.speech_emb.weight[:6561].double().norm(dim=1)
    slots = [j for j in hist.argsort().tolist() if j not in blocked][:len(source)]
    if len(slots)!=len(set(source)) or max(slots)>=6561:
        raise ValueError("Need disjoint in-vocabulary slots")
    return slots


def vowel(flow,src):
    # Onset and sustain from English "Ten men", "Many men" and "Meh".
    # Leave some of the original nasal transition in the last frame.
    if src in GROUPS[0]:
        return .75*flow[2369]+.25*flow[911]
    if src in GROUPS[1]:
        return .7*flow[2195]+.3*flow[4463]
    if src in (1499,1490,6180):
        return .6*flow[2192]+.2*flow[2276]+.2*flow[src]
    if src in (5289,5937):
        return .65*flow[737]+.35*flow[5]
    return flow[5]


@torch.inference_mode()
def build(backend,cfg):
    obs = observations(("m4_trace","m4_cal","m4_carriers"))
    model = backend._runner.model
    t3 = model.t3
    x = states(t3,{n:obs[n] for n in CARRIERS})
    w = t3.speech_head.weight.double()
    history = t3.speech_emb.weight.double()
    flow = model.s3gen.flow.input_embedding.weight.double()
    source = list(sum(GROUPS,()))
    slots = choose_slots(model,obs,source)
    head,sizes = support(x,w)
    acoustic = torch.stack([vowel(flow,i) for i in source])
    if flow.size(0)!=6561:
        raise ValueError("Expected native 8-trit flow vocabulary")
    # All three are ordinary weight row replacements. No special-token,
    # start, stop, text or sampler changes. Each alias has an unmodified
    # source, so English can use precisely the same native code as before.
    edits = {
        "t3_cfg.safetensors":[("speech_head.weight",0,slots,head),
                              ("speech_emb.weight",0,slots,history[source])],
        "s3gen.safetensors":[("flow.input_embedding.weight",0,slots,acoustic)],
    }
    return edits, {"source":source, "slots":slots, "competitors":sizes,
                   "max_history_norm":float(history[slots].norm(dim=1).max())}
