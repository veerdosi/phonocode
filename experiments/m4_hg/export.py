"""Export the exact selected coordinates. No calibration states leave scratch."""
import json

import torch
from safetensors import safe_open

from experiments.m4_hg.build import CHECKPOINTS, PIN, changed, check_name, digest
from experiments.m4_hg.worker import ROOT


def selection(name, note):
    if name in ("speech_head.weight","speech_emb.weight","flow.input_embedding.weight"):
        return 0,note["slots"]
    if ".self_attn." in name:
        part = "plane" if name.endswith(("q_proj.weight","k_proj.weight")) else "value"
        return int(name.endswith("o_proj.weight")),[64*note["head"]+note[part]]
    if ".mlp." in name or ".feed_forward." in name:
        return int(name.endswith(("down_proj.weight","w_2.weight"))),note["units"]
    raise ValueError(name)


@torch.inference_mode()
def main(backend,payload,out):
    trial = check_name(payload["checkpoint"])
    folder = ROOT/"runs"/trial
    audit = json.loads((folder/"audit.json").read_text())
    report = json.loads((folder/"constraints.json").read_text())
    note = audit["construction"]
    base,model = backend.base_model_dir,CHECKPOINTS/trial
    pin = json.loads(PIN.read_text())["sha256"]
    if not report["passed"] or changed(report)!=audit["layers"]:
        raise ValueError("Unverified trial")
    for f,h in audit["sha256"].items():
        if digest(model/f)!=h or digest(base/f)!=pin[f]:
            raise ValueError(f)
    rows = []
    for layer,stats in audit["layers"].items():
        f,key = stats["file"],stats["tensor_key"]
        axis,ids = selection(key,note)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate indices")
        with safe_open(str(base/f),framework="pt") as orig, safe_open(str(model/f),framework="pt") as new:
            tensor = new.get_tensor(key)
            tmp = orig.get_tensor(key).clone()
            vec = tensor.index_select(axis,torch.tensor(ids))
            tmp.index_copy_(axis,torch.tensor(ids),vec)
            if not torch.equal(tensor,tmp) or tensor.dtype!=torch.float32:
                raise ValueError(layer)
            vectors = vec.movedim(axis,0).contiguous()
        rows.append(dict(file=f, name=key, axis=axis, indexes=ids, vectors=vectors.tolist()))
    data = dict(checkpoint=trial,kind=audit["config"]["kind"],rows=rows,pin=pin,
                changes=report["changed_param_count"],sha256=audit["sha256"])
    (out/"export.json").write_text(json.dumps(data,allow_nan=False))
    return {"trial":trial,"tensors":len(rows),"changed":data["changes"]}
