"""Run isolated CPU tests on the allocated worker, with project-local temp files."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

from experiments.m1.worker import ROOT

# Restrict collection to the code paths involved in this milestone.
TESTS = {
    "controls_and_probes": (
        "random_edit_control_dense_and_sparse_matched_norm_and_immutables",
        "random_edit_control_seed_reproducibility_and_list_schema_and_cli",
        "inspect_t3_bpe_and_hooks_and_bit_exact_non_mutation",
        "inspect_s3gen_block_sensitivity_and_bit_exact_non_mutation",
        "probe_checksum_includes_scalar_batch_counter",
        "zero_gradient_modules_contain_no_grad_or_lora_calls",
    ),
    "rpc_contract": (
        "chatterbox_backend_probe_signature_and_s3gen_default_pair",
        "chatterbox_backend_eval_dev_signature_and_resident_adapters",
    ),
    "chatterbox_constraints": (
        "constants_pin_values",
        "get_locked_generation_kwargs_returns_fresh_copy",
        "validate_locked_decoding_rejects_overrides",
        "valid_edited_checkpoint_api_and_cli",
        "rejects_state_dict_key_mismatch",
        "rejects_tensor_shape_mismatch",
        "rejects_tensor_dtype_mismatch",
        "rejects_non_none_audio_prompt_in_official_mode",
    ),
}


def main(backend, payload, out):
    if importlib.util.find_spec("pytest") is None:
        return {"pytest":"unavailable"}
    nodes = [f"tests/test_{module}.py::test_{name}" for module, tests in TESTS.items() for name in tests]
    with tempfile.TemporaryDirectory(dir=ROOT/"worker",prefix="m1-tests-") as temp:
        env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", CUDA_VISIBLE_DEVICES="",
                   TMPDIR=temp, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider",
                                 "--basetemp",temp+"/pytest",*nodes],env=env,
                                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
    (out/"tests.log").write_text(result.stdout)
    summary = {"nodes":nodes,"exit_code":result.returncode,"summary":result.stdout.splitlines()[-1]}
    (out/"tests.json").write_text(json.dumps(summary,indent=2))
    return {"exit_code":result.returncode,"summary":summary["summary"]}
