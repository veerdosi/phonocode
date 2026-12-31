"""Inspect down-projection columns relative to stop and vowel readout directions."""
import json
import runpy
import torch
import torch.nn.functional as F


@torch.inference_mode()
def main(backend, payload, out):
    t3 = backend._runner.model.t3
    model = runpy.run_path("edits/m1_accent/apply_m1.py")
    w = t3.speech_head.weight
    scale = t3.tfmr.norm.weight
    report = {"norm":scale.mean().item(),"scale_rms":scale.square().mean().sqrt().item(),
              "rotary":getattr(t3.tfmr.rotary_emb,"inv_freq").tolist()}
    for pair in [("STOPS","TAPS"),("FACE","FACE_END"),("GOAT","GOAT_END")]:
        axis = (w[list(model[pair[0]])].mean(0)-w[list(model[pair[1]])].mean(0))*scale
        direction = F.normalize(axis,dim=0)
        result = {"axis_norm":float(axis.norm()),"layers":{}}
        for layer in (15,19,20,21,22,23,24,25,26,27,28,29):
            proj = t3.tfmr.layers[layer].mlp.down_proj.weight
            alignment = direction @ F.normalize(proj,dim=0)
            extreme = alignment.abs().topk(6).indices
            result["layers"][layer] = {
                "mean_col_norm":proj.norm(dim=0).mean().item(),
                "strongest":{int(i):round(alignment[i].item(),3) for i in extreme},
                "cosines":{int(i):round(alignment[i].item(),3) for i in (2257,1627,1117,2205,1340,2964,3033,1113,1077,1565,300,466,652,4036,4069,3263,2938,3456,61)}}
        report[pair[0]]=result
    (out/"directions.json").write_text(json.dumps(report))
    return {"scale":report["norm"]}
