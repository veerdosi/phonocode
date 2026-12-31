"""Independent reconstruction of the production edit, entirely on the worker."""
import json
import re
import runpy

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from experiments.m1.build import SCRIPT, audit_script, digest
from experiments.m1.worker import ROOT
from probes.inspect_t3 import compute_module_checksum


def identical(x, y):
    """Compare tensor content without depending on serialized header order."""
    return (x.shape == y.shape and x.dtype == y.dtype and
            torch.equal(x.contiguous().reshape(-1).view(torch.uint8),
                        y.contiguous().reshape(-1).view(torch.uint8)))


def verify_file(filename, transform, base, edited, original, locations):
    weights = load_file(str(base/filename),device="cpu")
    rebuilt = transform(weights)
    with safe_open(str(edited/filename),framework="pt") as a, \
         safe_open(str(original/filename),framework="pt") as b, \
         safe_open(str(base/filename),framework="pt") as frozen:
        assert set(a.keys()) == set(b.keys()) == set(rebuilt) == set(frozen.keys())
        for key, value in rebuilt.items():
            assert identical(weights[key], frozen.get_tensor(key)), key
            assert identical(value, a.get_tensor(key)), key
            assert identical(value, b.get_tensor(key)), key
            if value is weights[key] or identical(value, weights[key]):
                continue
            diff = value != weights[key]
            detail = {"file":filename,"count":diff.sum().item()}
            if diff.ndim==2:
                for axis, label in ((0,"columns"),(1,"rows")):
                    ix = diff.any(dim=axis).nonzero().flatten()
                    if len(ix)<diff.shape[1-axis]:
                        detail[label] = ix.tolist()
            locations[key] = detail
    return len(rebuilt)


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
    nt = torch.get_num_threads()
    locations = {}
    try:
        torch.set_num_threads(1)
        count = verify_file("t3_cfg.safetensors",model["transform"],base,edited,original,locations)
        if "s3gen.safetensors" not in checks:
            count += verify_file("s3gen.safetensors",model["acoustic"],base,edited,original,locations)
    finally:
        torch.set_num_threads(nt)
    assert locations and set(locations)==set(audit["layers"])
    for k, details in locations.items():
        assert details["count"] == audit["layers"][k]["changed_params"]
        assert details["file"] == audit["layers"][k]["file"]
    result = dict(trial=trial, tensors_bit_exact=count, script_sha256=audit["script_sha256"],
                  unchanged_sha256=checks, scalar_checksum_test=True, changed=locations)
    (out/"replication.json").write_text(json.dumps(result,indent=2))
    return {"bit_exact":count,"trial":trial}
