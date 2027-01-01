"""Run CPU-only repository checks inside the allocation, with scratch-local storage."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from experiments.m4_hg.build import audit_script
from experiments.m4_hg.worker import ROOT


def main(backend,payload,out):
    sources = sorted(Path("experiments/m4_hg").glob("*.py"))
    sources += sorted(Path("edits/m4_homographs").glob("*.py"))
    checks = {str(p):audit_script(p) for p in sources}
    with tempfile.TemporaryDirectory(dir=ROOT/"worker",prefix="m4-tests-") as temp:
        env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", CUDA_VISIBLE_DEVICES="",
                   TMPDIR=temp, PYTHONDONTWRITEBYTECODE="1")
        args = [sys.executable,"-m","pytest","-q","-p","no:cacheprovider",
                "--basetemp",temp+"/pytest","tests/test_chatterbox_constraints.py",
                "tests/test_devset_and_eval.py","tests/test_rpc_contract.py",
                "tests/test_m4_hg.py","tests/test_controls_and_probes.py",
                "--deselect=tests/test_controls_and_probes.py::test_lora_ceiling_flags_guards_and_smoke_test"]
        result = subprocess.run(args,env=env,capture_output=True,text=True,timeout=300)
    (out/"tests.log").write_text(result.stdout+result.stderr)
    summary = dict(source_sha256=checks,exit_code=result.returncode,
                   summary=(result.stdout or result.stderr).strip().splitlines()[-1])
    (out/"tests.json").write_text(json.dumps(summary,indent=2)+"\n")
    return {"exit_code":result.returncode,"summary":summary["summary"]}
