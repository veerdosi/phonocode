"""Post-selection attribution. All native traces must reproduce the scored WAVs.

Use speech prefixes from the base arm for a separate right-context test. Only
the text continuation differs within each controlled comparison. No decoded
audio is produced by that test and no hidden state is altered by a hook.
"""
import json
import tempfile
from pathlib import Path

import torch

from eval.eval_dev import save_wav
from experiments.m4_hg.build import digest
from experiments.m4_hg.evaluate import verified_weights
from experiments.m4_hg.trace import CACHE, capture, spikes
from experiments.m4_hg.worker import ROOT

GROUPS = {
    "dev": ("stage0_base","m4_final"),
    "unseen": ("m4_unseen_base","m4_unseen_final"),
    "screen": ("m4_screen_base","m4_bridge_c_screen"),
}


def arm_rows(name):
    return {r["id"]:r for r in map(json.loads,(ROOT/"runs"/name/"per_utterance.jsonl")
                                  .read_text().splitlines())}


def listen_again(backend, run, names, slots, cache):
    result = {}
    runner = backend._runner
    asr = backend._build_asr_evaluator()
    cases = arm_rows(run)
    for name in names:
        row = cases[name]
        audio,sr,record,x = capture(runner,row["text"])
        # Byte equality to the scored evaluation, before interpreting a trace.
        with tempfile.TemporaryDirectory(dir=CACHE,prefix="m4-audit-") as tmp:
            path = Path(tmp)/(name+".wav")
            save_wav(path,audio,sr)
            d = digest(path)
            if d!=digest(ROOT/"runs"/run/"wavs"/path.name):
                raise ValueError(f"Waveform differs from {run}/{name}")
        codes = record["codes"]
        if cache is not None:
            cache[name] = (x, record["first"], record["ids"])
        result[name] = {
            "sha256":d,"length":len(codes),"codes":codes,
            "slots":[[i,v] for i,v in enumerate(codes) if v in slots],
            "phones":spikes(asr,audio,sr),
        }
    return result


def context_test(t3, pairs, base, cache, slots):
    """Read unprocessed CFG margins, holding the base speech inputs constant.

    Use identical embeddings even on the random arm, whose scattered edits
    may otherwise affect unrelated speech-history rows. These comparisons
    isolate the map from inputs to logits. Only listen_again measures rollout.
    """
    result = {}
    for pair in pairs:
        english,hindi = pair+"E",pair+"H"
        ids = [cache[n][2] for n in (english,hindi)]
        locs = [next(j+2 for j in range(len(code)-1) if code[j:j+2]==[26,137]) for code in ids]
        if locs[0]!=locs[1] or ids[0][:locs[0]] != ids[1][:locs[1]]:
            raise ValueError(f"Different text prefixes in {pair}")
        for history in (english,hindi):
            marks = [i for i,ph in base[history]["phones"] if ph=="m"]
            if not marks:
                result[history] = {"reason":"no /m/ landmark"}
                continue
            reference,start,_ = cache[history]
            a = marks[0]//2
            b = min(a+5,reference.shape[1]-start)
            native = reference[:,start:start+b]
            values = dict(first_m=a, frames=list(range(a,b)), text_lengths=list(map(len,ids)))
            for text in (english,hindi):
                x,f,_ = cache[text]
                # Same native speech history and model. No sampling or synthesis.
                example = torch.cat([x[:,:f],native],dim=1)
                out = t3.tfmr(inputs_embeds=example,use_cache=False)
                y = t3.speech_head(out.last_hidden_state[:,f+a:f+b])
                cfg = 1.5*y[0]-.5*y[1]
                valid = torch.ones(6561,device=x.device,dtype=torch.bool)
                valid[slots] = False
                margin = cfg[:,slots[1]] - cfg[:,:6561][:,valid].amax(-1)
                values[text] = [round(v,4) for v in margin.tolist()]
            result[history] = values
    return result


@torch.inference_mode()
def main(backend,payload,out):
    group = payload["group"]
    f = ROOT/"runs"/"m4_final"
    source = json.loads((f/"replication.json").read_text())["trial"]
    trial = json.loads((ROOT/"runs"/source/"audit.json").read_text())
    if trial["sha256"]!=json.loads((f/"audit.json").read_text())["sha256"]:
        raise ValueError("Cannot attribute a different checkpoint")
    note = trial["construction"]
    slots = note["slots"]
    history = dict(zip(slots,note["source"],strict=True))
    ref,edit = GROUPS[group]
    cases = arm_rows(ref)
    names = payload.get("ids") or [k for k,r in cases.items()
                                  if r["homograph_result"] or k.startswith("R0_")]
    if not set(names)<=set(cases):
        raise ValueError("Unknown ID")
    CACHE.mkdir(exist_ok=True,parents=True)
    pairs = {"dev":(),"screen":("S2",),"unseen":("U1","U2","U3")}[group]
    cache = {}
    base = listen_again(backend,ref,names,slots,cache if pairs else None)
    t3 = backend._runner.model.t3
    frozen = context_test(t3,pairs,base,cache,slots)
    with verified_weights(backend,"m4_final"):
        active = listen_again(backend,edit,names,slots,None)
        context = context_test(t3,pairs,base,cache,slots)
    random = {}
    if pairs:
        with verified_weights(backend,"m4_random_control"):
            random = context_test(t3,pairs,base,cache,slots)
    shared = {}
    for pair in pairs:
        shared[pair] = {}
        for label,arm in (("base",base),("edit",active)):
            e,h = [arm[pair+s]["codes"] for s in "EH"]
            shared[pair][label] = next((j for j,(u,v) in enumerate(zip(e,h)) if u!=v),
                                       min(len(e),len(h)))
    combined = {}
    for n in names:
        a = base[n].pop("codes")
        b = active[n].pop("codes")
        proxy = [history.get(i,i) for i in b]
        def split(other):
            if other==a:
                return None
            return next((j for j,(i,k) in enumerate(zip(a,other)) if i!=k),min(len(a),len(other)))
        combined[n] = dict(base=base[n],edit=active[n],first_changed_code=split(b),
                           first_changed_history=split(proxy),pcm_equal=base[n]["sha256"]==active[n]["sha256"])
    info = {"group":group,"trial":source,"slots":slots,"all_pcm_verified":True,
            "cases":combined,"shared_initial_code_count":shared,
            "controlled_histories":context,"frozen_histories":frozen,"random_histories":random}
    (out/"routing.json").write_text(json.dumps(info,ensure_ascii=False,indent=1)+"\n")
    return {"count":len(names),"verified_wavs":2*len(names),"controlled_histories":list(context)}
