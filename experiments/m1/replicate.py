"""Independent CPU reconstruction check on a worker, without a second disk copy."""
import json
import re
import runpy

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from experiments.m1.build import SCRIPT, audit_script, digest
from experiments.m1.worker import ROOT
from probes.inspect_t3 import compute_module_checksum


@torch.inference_mode()
def main(backend, payload, out):
    trial = payload["trial"]
    if not re.fullmatch(r"m1_[a-z0-9_]+", trial):
        raise ValueError(trial)
    model = runpy.run_path(str(SCRIPT))
    base = backend.base_model_dir
    edited = ROOT / "checkpoints" / out.name
    original = ROOT / "checkpoints" / trial
    audit = json.loads((out / "audit.json").read_text())
    assert audit["script_sha256"] == audit_script(SCRIPT)
    assert all(json.loads((ROOT/"runs"/d.name/"constraints.json").read_text())["passed"]
               for d in (edited,original))
    batch = torch.nn.BatchNorm1d(4)
    before = compute_module_checksum(batch)
    batch.num_batches_tracked.add_(1)
    assert before != compute_module_checksum(batch)
    checks = {}
    for name in model["UNCHANGED"]:
        frozen = digest(base/name)
        assert digest(edited/name) == digest(original/name) == frozen, name
        checks[name] = frozen

    filename = "t3_cfg.safetensors"
    weights = load_file(str(base/filename),device="cpu")
    nt = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rebuilt = model["transform"](weights)
    finally:
        torch.set_num_threads(nt)
    count = 0
    locations = {}
    with safe_open(str(edited/filename),framework="pt") as a, safe_open(str(original/filename),framework="pt") as b:
        assert set(a.keys()) == set(b.keys()) == set(rebuilt)
        for key, value in rebuilt.items():
            assert torch.equal(value, a.get_tensor(key)), key
            assert torch.equal(value, b.get_tensor(key)), key
            if value is not weights[key] and not torch.equal(value, weights[key]):
                diff = value != weights[key]
                indices = (diff.any(dim=0)).nonzero().flatten()
                locations[key] = dict(count=diff.sum().item(), columns=indices.tolist())
            count += 1
    assert locations and sum(x["count"] for x in locations.values()) == sum(
        x["changed_params"] for x in audit["layers"].values())
    result = dict(trial=trial, tensors_bit_exact=count, script_sha256=audit["script_sha256"],
                  unchanged_sha256=checks, scalar_checksum_test=True, changed=locations)
    (out/"replication.json").write_text(json.dumps(result,indent=2))
    return {"bit_exact":count,"trial":trial}
