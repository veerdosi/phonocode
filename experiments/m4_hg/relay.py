"""Can a low-energy residual direction convey a sense bit to the code table?"""
import json
import runpy

import torch
import torch.nn.functional as F

from experiments.m4_hg.aliases import CARRIERS, LANDMARK, observations
from experiments.m4_hg.features import inputs, project_off, replay


def read(t3,obs,layer):
    x,scale,g = {},{},{}
    for n,row in obs.items():
        state = []
        def raw_input(_module,args,_out):
            state.append(args[0].detach().clone())
        hook = t3.tfmr.norm.register_forward_hook(raw_input)
        try:
            raw,hidden = replay(t3,inputs(row,t3.speech_emb.weight.device),[layer])
        finally:
            hook.remove()
        z = hidden[-1][:,row["first"]:].double()
        x[n] = 1.5*z[0] - .5*z[1]
        scale[n] = state[0][:,row["first"]:].double().square().mean(-1).sqrt()
        g[n] = raw[layer][:,row["first"]:].double()
    return x,scale,g


def axis(t3,x):
    y = torch.cat([x[n] for n in CARRIERS])
    gamma = t3.tfmr.norm.weight.double()
    stable = gamma.abs().clamp(min=.05)
    residual = y/stable
    # Seek a quiet residual direction with respect to both the actual
    # activations and the full native readout, not a fitted output map.
    other = t3.speech_head.weight[:6561].double()*stable
    eig,vec = torch.linalg.eigh(residual.T@residual + other.T@other)
    direction = vec[:,0]
    direction = direction*torch.sign(direction[direction.abs().argmax()])
    detector = direction/stable
    center = y.mean(0)
    modes = torch.linalg.eigh((y-center).T@(y-center))[1][:,-64:].T
    b = project_off(center,list(modes))
    return direction,detector,b/(b@center)


@torch.inference_mode()
def diagnostic(backend,obs):
    t3 = backend._runner.model.t3
    plan = runpy.run_module("experiments.m4_hg.construct")["plan"]
    layer,idx,gate,up,down,note = plan(backend,{"kind":"sustain"})
    x,scale,g = read(t3,obs,layer)
    r,u,b = axis(t3,x)
    sense = {}
    for n,z in g.items():
        # Linear residual path only. This is a diagnostic estimate, not a
        # forward-pass intervention. Nonlinear downstream changes are unknown.
        a = F.silu(z@gate.T)*(z@up.T)
        s = (a[...,0]-a[...,1])*down[:,0].norm()/note["value_norm"]
        sense[n] = 1.5*s[0]/scale[n][0]-.5*s[1]/scale[n][1]
    return x,sense,r,u,b, (layer,idx,gate,up,down[:,0].norm()/note["value_norm"])


@torch.inference_mode()
def main(backend,payload,out):
    obs = observations(("m4_trace","m4_cal","m4_carriers"))
    x,sense,r,u,b,parts = diagnostic(backend,obs)
    result = {"direction":float(r.norm()),"detector":float(u.norm()),"b":float(b.norm()),"samples":{}}
    for n,z in x.items():
        t = LANDMARK.get(n,-20)
        s = sense[n].clone()
        local = []
        if t>0:
            local = [round(q,3) for q in s[t-2:t+6].tolist()]
            s[t-2:t+6] = 0
        result["samples"][n] = dict(local=local, off=round(float(s.abs().max()),3),
                                  noise=round(float((z@u).abs().max()),3),
                                  drift=round(float((z@b-1).abs().max()),3))
    (out/"relay.json").write_text(json.dumps(result))
    return {"detector":float(u.norm())}
