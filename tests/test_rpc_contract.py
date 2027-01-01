"""Dry-run local tests for Option B warm-worker JSON RPC contract, configs, and scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pytest
import torch
import torch.nn as nn

from hpc.rpc_schema import (
    atomic_write_json,
    load_hpc_config,
    load_model_pin,
    make_request,
    parse_response,
    read_json_file,
    validate_model_pin,
)
from hpc.warm_worker import (
    CTCScorerAdapter,
    ChatterboxWarmBackend,
    InMemoryMockBackend,
    WarmWorker,
    WhisperTranscriberAdapter,
    _validate_monolingual_base_dir,
    main as warm_worker_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _wait_for_file(path: Path, timeout: float = 5.0, poll: float = 0.01) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return read_json_file(path)
        time.sleep(poll)
    raise TimeoutError(f"Timed out waiting for {path}")


def _wait_for_state(status_file: Path, expected_state: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_state = None
    while time.monotonic() < deadline:
        if status_file.is_file():
            try:
                st = read_json_file(status_file)
                last_state = st.get("state")
                if last_state == expected_state:
                    return st
            except (json.JSONDecodeError, OSError):
                pass
        time.sleep(0.01)
    raise TimeoutError(f"Timed out waiting for state={expected_state!r} (last={last_state!r})")


def _make_worker_dirs(tmp_path: Path) -> dict[str, Path]:
    worker_root = tmp_path / "worker"
    return {
        "queue_dir": worker_root / "queue",
        "inflight_dir": worker_root / "inflight",
        "results_dir": worker_root / "results",
        "status_file": worker_root / "status.json",
    }


def test_hpc_yaml_schema() -> None:
    cfg = load_hpc_config(CONFIG_DIR / "hpc.yaml")

    assert cfg["host"] == "aspire2a"
    assert cfg["project_id"] == "personal-veer001"
    assert cfg["queue"] == "normal"
    assert cfg["resources"] == "select=1:ngpus=1"
    assert cfg["walltime"] == "02:00:00"
    assert cfg["frozen_dir"] == "/home/users/ntu/veer001/phonocode_frozen"
    assert cfg["base_model_dir"] == "/home/users/ntu/veer001/phonocode_frozen/chatterbox_base"
    assert cfg["scratch_dir"] == "/scratch/users/ntu/veer001/phonocode"
    assert cfg["hf_cache_dir"] == "/scratch/users/ntu/veer001/phonocode/hf_cache"
    assert cfg["venv_dir"] == "/scratch/users/ntu/veer001/phonocode/venv"
    assert cfg["modules"] == ["python/3.11.7-gcc11", "cuda/12.2.2", "ffmpeg/5.0.1"]

    worker = cfg["worker"]
    assert worker["queue_dir"] == "/scratch/users/ntu/veer001/phonocode/worker/queue"
    assert worker["inflight_dir"] == "/scratch/users/ntu/veer001/phonocode/worker/inflight"
    assert worker["results_dir"] == "/scratch/users/ntu/veer001/phonocode/worker/results"
    assert worker["status_file"] == "/scratch/users/ntu/veer001/phonocode/worker/status.json"
    assert worker["idle_timeout_sec"] == 1800
    assert worker["poll_interval_sec"] == 1.0
    assert worker["heartbeat_interval_sec"] == 30

    assert cfg["eval_models"] == [
        "openai/whisper-large-v3",
        "vasista22/whisper-hindi-large-v2",
        "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
        "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
    ]


def test_model_pin_json_schema() -> None:
    pin = load_model_pin(CONFIG_DIR / "model_pin.json")

    assert pin["repo_id"] == "ResembleAI/chatterbox"
    assert pin["files"] == [
        "ve.safetensors",
        "t3_cfg.safetensors",
        "s3gen.safetensors",
        "tokenizer.json",
        "conds.pt",
    ]
    assert set(pin["forbidden_patterns"]) >= {"mtl_*", "t3_23lang*", "t3_mtl23ls_*"}
    assert pin["commit_sha"] is None or (isinstance(pin["commit_sha"], str) and len(pin["commit_sha"]) == 40)
    assert isinstance(pin["sha256"], dict)

    # Reject multilingual filenames
    bad_pin = dict(pin)
    bad_pin["files"] = [
        "ve.safetensors",
        "t3_23lang.safetensors",
        "s3gen.safetensors",
        "tokenizer.json",
        "conds.pt",
    ]
    errs = validate_model_pin(bad_pin)
    assert errs, "Expected validate_model_pin to reject t3_23lang.safetensors"


def test_shell_scripts_syntax_and_hpc_hygiene() -> None:
    sh_scripts = sorted(SCRIPTS_DIR.glob("*.sh"))
    pbs_scripts = sorted(SCRIPTS_DIR.glob("*.pbs"))
    assert len(sh_scripts) == 3
    assert len(pbs_scripts) == 2

    for script in sh_scripts + pbs_scripts:
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {script.name}: {res.stderr}"
        text = script.read_text(encoding="utf-8")
        assert "phonocode_heldout" not in text, f"{script.name} must never reference phonocode_heldout"

    for script in sh_scripts:
        assert os.access(script, os.X_OK), f"{script.name} must be executable (chmod +x)"

    common_txt = (SCRIPTS_DIR / "hpc_common.sh").read_text(encoding="utf-8")
    assert "ssh -o BatchMode=yes aspire2a" in common_txt
    assert 'rsync -az -e "ssh -o BatchMode=yes"' in common_txt
    assert "ssh -o BatchMode=yes -O check aspire2a" in common_txt
    assert "qstat -u" in common_txt
    assert "qstat -fx" in common_txt

    download_txt = (SCRIPTS_DIR / "download_assets.pbs").read_text(encoding="utf-8")
    assert "#PBS -P personal-veer001" in download_txt
    assert "#PBS -q normal" in download_txt
    assert "#PBS -l select=1:ncpus=2:mem=16G" in download_txt
    assert "#PBS -l walltime=01:00:00" in download_txt
    assert "hf_hub_download" in download_txt
    # Ensure snapshot_download is never called in executable code lines
    non_comment_lines = [ln for ln in download_txt.splitlines() if not ln.lstrip().startswith("#")]
    assert "snapshot_download" not in "\n".join(non_comment_lines)

    worker_pbs_txt = (SCRIPTS_DIR / "start_warm_worker.pbs").read_text(encoding="utf-8")
    assert "#PBS -P personal-veer001" in worker_pbs_txt
    assert "#PBS -q normal" in worker_pbs_txt
    assert "#PBS -l select=1:ngpus=1" in worker_pbs_txt
    assert "#PBS -l walltime=02:00:00" in worker_pbs_txt
    assert "HF_HUB_OFFLINE=1" in worker_pbs_txt
    assert "TRANSFORMERS_OFFLINE=1" in worker_pbs_txt


def test_rpc_lifecycle_and_reload_weights_keeps_asr_and_ve_resident(tmp_path: Path) -> None:
    dirs = _make_worker_dirs(tmp_path)
    backend = InMemoryMockBackend()
    worker = WarmWorker(
        **dirs,
        backend=backend,
        idle_timeout_sec=10.0,
        poll_interval_sec=0.01,
        heartbeat_interval_sec=0.05,
        pbs_job_id="123456.pbs101",
        exec_host="gpu01.aspire2a",
    )

    exit_reasons: list[str] = []
    thread = threading.Thread(target=lambda: exit_reasons.append(worker.run()), daemon=True)
    thread.start()

    try:
        # 1. Verify status.json startup -> idle
        st = _wait_for_state(dirs["status_file"], "idle")
        assert st["PBS_JOBID"] == "123456.pbs101"
        assert st["exec_host"] == "gpu01.aspire2a"
        assert st["loaded_weights"] == "base"
        assert st["idle_remaining_sec"] > 0.0
        assert len(st["eval_models_loaded"]) == 4
        assert backend.tts_load_count == 1
        assert backend.asr_load_count == 1
        assert backend.speaker_encoder_load_count == 1

        # 2. synth
        synth_out = tmp_path / "runs" / "exp_synth"
        req_synth = make_request(
            "synth",
            payload={"text": "Namaste dosto, welcome back.", "output_dir": str(synth_out)},
            job_id="job_synth_01",
        )
        atomic_write_json(dirs["queue_dir"] / f"{req_synth.job_id}.json", req_synth.to_dict())
        raw_resp = _wait_for_file(dirs["results_dir"] / f"{req_synth.job_id}.done.json")
        resp = parse_response(raw_resp)
        assert resp.status == "ok"
        assert resp.pbs_job_id == "123456.pbs101"
        assert resp.hostname == "gpu01.aspire2a"
        assert len(resp.artifacts["wavs"]) == 1
        wav_path = Path(resp.artifacts["wavs"][0])
        assert wav_path.is_file()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == 24000
            assert wf.getnframes() > 0

        # 3. eval_dev
        eval_out = tmp_path / "runs" / "exp_eval"
        req_eval = make_request(
            "eval_dev",
            payload={"exp_id": "exp_eval", "output_dir": str(eval_out)},
            job_id="job_eval_01",
        )
        atomic_write_json(dirs["queue_dir"] / f"{req_eval.job_id}.json", req_eval.to_dict())
        resp_eval = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_eval.job_id}.done.json"))
        assert resp_eval.status == "ok"
        assert (eval_out / "metrics.json").is_file()

        # 4. probe
        probe_out = tmp_path / "runs" / "exp_probe"
        req_probe = make_request(
            "probe",
            payload={"target": "both", "output_dir": str(probe_out)},
            job_id="job_probe_01",
        )
        atomic_write_json(dirs["queue_dir"] / f"{req_probe.job_id}.json", req_probe.to_dict())
        resp_probe = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_probe.job_id}.done.json"))
        assert resp_probe.status == "ok"
        assert resp_probe.metrics["weights_unchanged"] is True
        assert (probe_out / "probe_summary.json").is_file()

        # 5. reload_weights -> swaps ONLY TTS weights; ASR & speaker encoder stay resident
        edited_weights = "/scratch/users/ntu/veer001/phonocode/edits/m1_edit_01"
        req_reload = make_request(
            "reload_weights",
            payload={"weights_path": edited_weights},
            job_id="job_reload_01",
        )
        atomic_write_json(dirs["queue_dir"] / f"{req_reload.job_id}.json", req_reload.to_dict())
        resp_reload = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_reload.job_id}.done.json"))
        assert resp_reload.status == "ok"
        assert resp_reload.artifacts["loaded_weights"] == edited_weights
        assert resp_reload.metrics["asr_reloaded"] is False
        assert resp_reload.metrics["speaker_encoder_reloaded"] is False
        assert backend.asr_load_count == 1
        assert backend.speaker_encoder_load_count == 1
        assert backend.tts_load_count == 1
        assert backend.weight_reload_count == 1
        # The worker writes the response before publishing its new idle status.
        assert _wait_for_state(dirs["status_file"], "idle")["loaded_weights"] == edited_weights

        # Restore base weights
        req_restore = make_request(
            "reload_weights",
            payload={"weights_path": None},
            job_id="job_reload_base",
        )
        atomic_write_json(dirs["queue_dir"] / f"{req_restore.job_id}.json", req_restore.to_dict())
        resp_restore = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_restore.job_id}.done.json"))
        assert resp_restore.status == "ok"
        assert resp_restore.artifacts["loaded_weights"] == "base"
        assert backend.asr_load_count == 1
        assert backend.speaker_encoder_load_count == 1
        assert backend.weight_reload_count == 2
        assert _wait_for_state(dirs["status_file"], "idle")["loaded_weights"] == "base"

        # 6. shutdown
        req_shut = make_request("shutdown", payload={"reason": "test_complete"}, job_id="job_shutdown_01")
        atomic_write_json(dirs["queue_dir"] / f"{req_shut.job_id}.json", req_shut.to_dict())
        resp_shut = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_shut.job_id}.done.json"))
        assert resp_shut.status == "ok"
        assert resp_shut.artifacts["acknowledged"] is True

        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert exit_reasons == ["shutdown"]
        final_status = read_json_file(dirs["status_file"])
        assert final_status["state"] == "exited"
        assert final_status["exit_reason"] == "shutdown"
        assert final_status["jobs_completed"] == 6
        assert final_status["jobs_failed"] == 0
        assert list(dirs["inflight_dir"].iterdir()) == []
    finally:
        worker.request_stop("test_cleanup")
        thread.join(timeout=2.0)


def test_atomic_tmp_to_json_visibility(tmp_path: Path) -> None:
    dirs = _make_worker_dirs(tmp_path)
    backend = InMemoryMockBackend()
    worker = WarmWorker(
        **dirs,
        backend=backend,
        idle_timeout_sec=10.0,
        poll_interval_sec=0.01,
        heartbeat_interval_sec=0.1,
    )
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()

    try:
        _wait_for_state(dirs["status_file"], "idle")

        # Write temporary files that MUST be ignored until atomically renamed to *.json
        req = make_request("synth", payload={"text": "Atomic test"}, job_id="job_atomic_01")
        tmp_req_path = dirs["queue_dir"] / ".job_atomic_01.json.tmp"
        tmp_req_path.write_text(json.dumps(req.to_dict()), encoding="utf-8")

        visible_tmp_path = dirs["queue_dir"] / "job_other.json.tmp"
        visible_tmp_path.write_text("{partial", encoding="utf-8")

        time.sleep(0.1)
        assert backend.calls == []
        assert not (dirs["results_dir"] / "job_atomic_01.done.json").exists()

        # Atomically rename .tmp -> .json
        os.replace(tmp_req_path, dirs["queue_dir"] / "job_atomic_01.json")
        resp = parse_response(_wait_for_file(dirs["results_dir"] / "job_atomic_01.done.json"))
        assert resp.status == "ok"
        assert len(backend.calls) == 1
        assert [p.name for p in dirs["results_dir"].glob("*.tmp")] == []

        # Clean shutdown
        shut = make_request("shutdown", job_id="job_atomic_shut")
        atomic_write_json(dirs["queue_dir"] / f"{shut.job_id}.json", shut.to_dict())
        _wait_for_file(dirs["results_dir"] / f"{shut.job_id}.done.json")
        thread.join(timeout=5.0)
        assert not thread.is_alive()
    finally:
        worker.request_stop("test_cleanup")
        thread.join(timeout=2.0)


def test_malformed_json_resilience(tmp_path: Path) -> None:
    dirs = _make_worker_dirs(tmp_path)
    backend = InMemoryMockBackend()
    worker = WarmWorker(
        **dirs,
        backend=backend,
        idle_timeout_sec=10.0,
        poll_interval_sec=0.01,
        heartbeat_interval_sec=0.1,
    )
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()

    try:
        _wait_for_state(dirs["status_file"], "idle")

        # 1. Broken JSON syntax
        (dirs["queue_dir"] / "bad_syntax.json").write_text("{not valid json", encoding="utf-8")
        resp_bad = parse_response(_wait_for_file(dirs["results_dir"] / "bad_syntax.done.json"))
        assert resp_bad.status == "error"
        assert resp_bad.error and "Malformed RPC request" in resp_bad.error

        # 2. Valid JSON but invalid schema / unsupported task
        atomic_write_json(
            dirs["queue_dir"] / "bad_task.json",
            {
                "schema_version": "1.0",
                "job_id": "bad_task",
                "task": "train_lora_forbidden",
                "created_at": "2026-01-01T00:00:00Z",
                "payload": {},
            },
        )
        resp_task = parse_response(_wait_for_file(dirs["results_dir"] / "bad_task.done.json"))
        assert resp_task.status == "error"
        assert resp_task.error and "Unsupported task" in resp_task.error

        # 3. Task handler runtime error does not kill worker
        req_fail = make_request("synth", payload={"fail_for_test": True}, job_id="job_fail_01")
        atomic_write_json(dirs["queue_dir"] / f"{req_fail.job_id}.json", req_fail.to_dict())
        resp_fail = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_fail.job_id}.done.json"))
        assert resp_fail.status == "error"
        assert resp_fail.error and "Simulated synth failure" in resp_fail.error

        # 4. Worker is still alive and serves the next valid request cleanly
        req_ok = make_request("synth", payload={"text": "Still alive"}, job_id="job_recover_01")
        atomic_write_json(dirs["queue_dir"] / f"{req_ok.job_id}.json", req_ok.to_dict())
        resp_ok = parse_response(_wait_for_file(dirs["results_dir"] / f"{req_ok.job_id}.done.json"))
        assert resp_ok.status == "ok"

        shut = make_request("shutdown", job_id="job_resilience_shut")
        atomic_write_json(dirs["queue_dir"] / f"{shut.job_id}.json", shut.to_dict())
        _wait_for_file(dirs["results_dir"] / f"{shut.job_id}.done.json")
        thread.join(timeout=5.0)
        assert not thread.is_alive()
    finally:
        worker.request_stop("test_cleanup")
        thread.join(timeout=2.0)


def test_idle_watchdog_auto_exit(tmp_path: Path) -> None:
    dirs = _make_worker_dirs(tmp_path)
    backend = InMemoryMockBackend()
    worker = WarmWorker(
        **dirs,
        backend=backend,
        idle_timeout_sec=0.2,
        poll_interval_sec=0.02,
        heartbeat_interval_sec=0.05,
    )

    t0 = time.monotonic()
    reason = worker.run()
    elapsed = time.monotonic() - t0

    assert reason == "idle_timeout"
    assert 0.18 <= elapsed < 2.0
    final_status = read_json_file(dirs["status_file"])
    assert final_status["state"] == "exited"
    assert final_status["exit_reason"] == "idle_timeout"
    assert final_status["idle_remaining_sec"] == 0.0


def test_cli_idle_timeout_env_override_dry_run_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = _make_worker_dirs(tmp_path)
    monkeypatch.setenv("IDLE_TIMEOUT_SEC", "0.2")

    t0 = time.monotonic()
    rc = warm_worker_main(
        [
            "--config",
            str(CONFIG_DIR / "hpc.yaml"),
            "--queue-dir",
            str(dirs["queue_dir"]),
            "--inflight-dir",
            str(dirs["inflight_dir"]),
            "--results-dir",
            str(dirs["results_dir"]),
            "--status-file",
            str(dirs["status_file"]),
            "--poll-interval-sec",
            "0.02",
            "--heartbeat-interval-sec",
            "0.05",
            "--dry-run-mock",
        ]
    )
    elapsed = time.monotonic() - t0

    assert rc == 0
    assert 0.18 <= elapsed < 2.0
    final_status = read_json_file(dirs["status_file"])
    assert final_status["state"] == "exited"
    assert final_status["exit_reason"] == "idle_timeout"
    assert final_status["idle_timeout_sec"] == pytest.approx(0.2, abs=0.01)


def test_hpc_common_exports_all_helpers() -> None:
    cmd = (
        f'source "{SCRIPTS_DIR / "hpc_common.sh"}" && '
        "for fn in check_aspire2a_socket hpc_qstat hpc_job_info hpc_ssh "
        "hpc_rsync_to_scratch hpc_rsync_from_scratch; do "
        'declare -F "$fn" >/dev/null || exit 1; done'
    )
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    assert res.returncode == 0, f"hpc_common.sh helper check failed: {res.stderr}"


def test_validate_monolingual_base_dir(tmp_path: Path) -> None:
    base = tmp_path / "chatterbox_base"
    base.mkdir()
    for fname in (
        "ve.safetensors",
        "t3_cfg.safetensors",
        "s3gen.safetensors",
        "tokenizer.json",
        "conds.pt",
    ):
        (base / fname).write_bytes(b"ok")

    _validate_monolingual_base_dir(base)

    # Inject a forbidden multilingual file
    bad_file = base / "t3_mtl23ls_v2.safetensors"
    bad_file.write_bytes(b"forbidden")
    with pytest.raises(RuntimeError, match="Forbidden multilingual"):
        _validate_monolingual_base_dir(base)


def test_chatterbox_backend_eval_dev_signature_and_resident_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signature-locked test for ChatterboxWarmBackend.eval_dev vs real eval.eval_dev.run_eval_dev."""
    captured_calls: list[dict[str, Any]] = []

    class _StubDualASREvaluator:
        def __init__(
            self,
            *,
            whisper_v3: Any = None,
            whisper_hi: Any = None,
            ctc_ipa: Any = None,
            ctc_hindi: Any = None,
        ) -> None:
            self.whisper_v3 = whisper_v3
            self.whisper_hi = whisper_hi
            self.ctc_ipa = ctc_ipa
            self.ctc_hindi = ctc_hindi

    # Exact keyword-only signature of eval/eval_dev.py:run_eval_dev
    def _stub_run_eval_dev(
        *,
        exp_id: str,
        prompts_path: str | Path = Path("data/dev_prompts.jsonl"),
        output_root: str | Path = Path("runs"),
        runner: Any = None,
        base_model_dir: Any = None,
        edited_weights: Any = None,
        wav_dir: Any = None,
        base_wav_dir: Any = None,
        audio_prompt_path: Any = None,
        baseline_metrics_path: Any = None,
        asr_evaluator: Any = None,
        speaker_evaluator: Any = None,
        seed: int = 1337,
        bootstrap_b: int = 2000,
        bootstrap_seed: int = 42,
        device: Any = None,
        limit: Any = None,
    ) -> dict[str, Any]:
        assert prompts_path is not None, "prompts_path must never be passed as None"
        assert Path(output_root) / exp_id == tmp_path / "runs" / exp_id
        captured_calls.append(
            {
                "exp_id": exp_id,
                "prompts_path": prompts_path,
                "output_root": output_root,
                "runner": runner,
                "base_model_dir": base_model_dir,
                "base_wav_dir": base_wav_dir,
                "audio_prompt_path": audio_prompt_path,
                "baseline_metrics_path": baseline_metrics_path,
                "asr_evaluator": asr_evaluator,
                "seed": seed,
                "device": device,
                "limit": limit,
            }
        )
        return {"exp_id": exp_id, "overall": {"whisper_en_wer": 0.1}}

    eval_pkg = types.ModuleType("eval")
    asr_mod = types.ModuleType("eval.asr_metrics")
    asr_mod.DualASREvaluator = _StubDualASREvaluator  # type: ignore[attr-defined]
    eval_dev_mod = types.ModuleType("eval.eval_dev")
    eval_dev_mod.run_eval_dev = _stub_run_eval_dev  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "eval", eval_pkg)
    monkeypatch.setitem(sys.modules, "eval.asr_metrics", asr_mod)
    monkeypatch.setitem(sys.modules, "eval.eval_dev", eval_dev_mod)

    class _FakeWhisperProcessor:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.seen_sr: list[int] = []
            self.seen_len: list[int] = []

        def __call__(self, audio: Any, sampling_rate: int, return_tensors: str = "pt") -> dict[str, Any]:
            self.seen_sr.append(sampling_rate)
            self.seen_len.append(len(audio))
            return {"input_features": torch.zeros((1, 80, 10), dtype=torch.float32)}

        def batch_decode(self, ids: Any, skip_special_tokens: bool = True) -> list[str]:
            return [f"{self.tag}_transcript"]

    class _FakeWhisperModel:
        dtype = torch.float32

        def __init__(self) -> None:
            self.gen_calls: list[dict[str, Any]] = []

        def generate(self, **kwargs: Any) -> torch.Tensor:
            assert not torch.is_grad_enabled()
            self.gen_calls.append(kwargs)
            return torch.tensor([[1, 2, 3]])

    class _FakeCTCProcessor:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.seen_sr: list[int] = []

        def __call__(self, audio: Any, sampling_rate: int, return_tensors: str = "pt") -> dict[str, Any]:
            self.seen_sr.append(sampling_rate)
            return {"input_values": torch.zeros((1, len(audio)), dtype=torch.float32)}

        def batch_decode(self, ids: Any) -> list[str]:
            return [f"{self.tag}_ctc"]

    class _FakeCTCModel:
        def __call__(self, **kwargs: Any) -> Any:
            assert not torch.is_grad_enabled()
            return types.SimpleNamespace(logits=torch.tensor([[[0.1, 0.9], [0.8, 0.2]]]))

    base_dir = tmp_path / "chatterbox_base"
    base_dir.mkdir()
    backend = ChatterboxWarmBackend(
        base_model_dir=base_dir,
        eval_models=[
            "openai/whisper-large-v3",
            "vasista22/whisper-hindi-large-v2",
            "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
            "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
        ],
        device="cpu",
    )
    backend._torch = torch
    backend._runner = object()

    w_v3_proc, w_v3_model = _FakeWhisperProcessor("v3"), _FakeWhisperModel()
    w_hi_proc, w_hi_model = _FakeWhisperProcessor("hi"), _FakeWhisperModel()
    c_ipa_proc, c_ipa_model = _FakeCTCProcessor("ipa"), _FakeCTCModel()
    c_hi_proc, c_hi_model = _FakeCTCProcessor("hi_ctc"), _FakeCTCModel()

    backend._eval_handles = {
        "openai/whisper-large-v3": {"processor": w_v3_proc, "model": w_v3_model},
        "vasista22/whisper-hindi-large-v2": {"processor": w_hi_proc, "model": w_hi_model},
        "facebook/wav2vec2-xlsr-53-espeak-cv-ft": {"processor": c_ipa_proc, "model": c_ipa_model},
        "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200": {"processor": c_hi_proc, "model": c_hi_model},
    }

    out_dir = tmp_path / "runs" / "exp_sig_check"
    artifacts, result = backend.eval_dev(
        {
            "output_dir": str(out_dir),
            "base_wav_dir": str(tmp_path / "base_wavs"),
            "seed": 2025,
            "limit": 4,
        }
    )

    assert result["exp_id"] == "exp_sig_check"
    assert Path(artifacts["metrics_json"]) == out_dir / "metrics.json"
    assert (out_dir / "metrics.json").is_file()
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["exp_id"] == "exp_sig_check"
    assert call["output_root"] == tmp_path / "runs"
    assert call["prompts_path"] == Path("data/dev_prompts.jsonl")
    assert call["base_wav_dir"] == str(tmp_path / "base_wavs")
    assert call["seed"] == 2025
    assert call["limit"] == 4
    assert call["device"] == "cpu"

    ev = call["asr_evaluator"]
    assert isinstance(ev, _StubDualASREvaluator)
    assert isinstance(ev.whisper_v3, WhisperTranscriberAdapter)
    assert isinstance(ev.whisper_hi, WhisperTranscriberAdapter)
    assert isinstance(ev.ctc_ipa, CTCScorerAdapter)
    assert isinstance(ev.ctc_hindi, CTCScorerAdapter)

    # Exercise adapters at 24 kHz -> verify 16 kHz resampling and transcribe signatures
    audio_24k = np.zeros(2400, dtype=np.float32)  # 0.1s at 24 kHz -> 1600 samples at 16 kHz
    assert ev.whisper_v3.transcribe(audio_24k, 24000, language="en", task="transcribe") == "v3_transcript"
    assert w_v3_proc.seen_sr == [16000]
    assert abs(w_v3_proc.seen_len[0] - 1600) <= 2
    assert w_v3_model.gen_calls[0]["language"] == "en"
    assert w_v3_model.gen_calls[0]["task"] == "transcribe"

    assert ev.whisper_hi.transcribe(audio_24k, 24000) == "hi_transcript"
    assert "language" not in w_hi_model.gen_calls[0]

    assert ev.ctc_ipa.transcribe(audio_24k, 24000) == "ipa_ctc"
    assert c_ipa_proc.seen_sr == [16000]
    assert ev.ctc_hindi.transcribe(audio_24k, 24000) == "hi_ctc_ctc"
    assert c_hi_proc.seen_sr == [16000]

    # Explicit prompts_path forwarding
    out_dir_2 = tmp_path / "runs" / "exp_custom_prompts"
    backend.eval_dev({"output_dir": str(out_dir_2), "prompts_path": str(tmp_path / "custom.jsonl")})
    assert captured_calls[1]["prompts_path"] == str(tmp_path / "custom.jsonl")


def test_chatterbox_backend_probe_signature_and_s3gen_default_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Signature-locked test for ChatterboxWarmBackend.probe vs real inspect_t3 & inspect_s3gen."""
    t3_calls: list[dict[str, Any]] = []
    s3gen_calls: list[dict[str, Any]] = []

    class _MockT3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

    class _MockS3Gen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self.inference_calls: list[dict[str, Any]] = []

        def inference(self, *, speech_tokens: Any, ref_dict: Any, finalize: bool = True) -> torch.Tensor:
            self.inference_calls.append(
                {"speech_tokens": speech_tokens, "ref_dict": ref_dict, "finalize": finalize}
            )
            return torch.zeros((1, 8))

    # Exact signatures of probes/inspect_t3.py:inspect_t3 and probes/inspect_s3gen.py:inspect_s3gen
    def _stub_inspect_t3(
        model: Optional[nn.Module] = None,
        tokenizer_path: Optional[str | Path] = None,
        hindi_words: Sequence[str] = (),
        english_words: Sequence[str] = (),
        contrast_pairs: Optional[Sequence[Any]] = None,
        output_dir: Optional[str | Path] = None,
        cache_format: str = "npz",
        forward_fn: Any = None,
    ) -> dict[str, Any]:
        assert isinstance(model, nn.Module), f"Expected nn.Module for T3, got {type(model)}"
        t3_calls.append(
            {
                "model": model,
                "tokenizer_path": tokenizer_path,
                "contrast_pairs": contrast_pairs,
                "output_dir": output_dir,
                "cache_format": cache_format,
            }
        )
        return {"ok": True, "layers": 1}

    def _stub_inspect_s3gen(
        model: nn.Module,
        contrast_pairs: Sequence[Mapping[str, Any]],
        target_submodules: Optional[Sequence[str]] = None,
        output_dir: Optional[str | Path] = None,
        cache_format: str = "npz",
        forward_fn: Any = None,
    ) -> dict[str, Any]:
        assert isinstance(model, nn.Module), f"Expected nn.Module for S3Gen, got {type(model)}"
        assert len(contrast_pairs) >= 1
        assert forward_fn is not None
        # Verify forward_fn supports both 1-arg (tokens) and 2-arg (model, tokens) invocation
        tok_a = contrast_pairs[0]["a"]
        forward_fn(tok_a)
        forward_fn(model, contrast_pairs[0]["b"])
        s3gen_calls.append(
            {
                "model": model,
                "contrast_pairs": contrast_pairs,
                "target_submodules": target_submodules,
                "output_dir": output_dir,
                "cache_format": cache_format,
                "forward_fn": forward_fn,
            }
        )
        return {"ok": True, "blocks": 1}

    probes_pkg = types.ModuleType("probes")
    t3_mod = types.ModuleType("probes.inspect_t3")
    t3_mod.inspect_t3 = _stub_inspect_t3  # type: ignore[attr-defined]
    s3gen_mod = types.ModuleType("probes.inspect_s3gen")
    s3gen_mod.inspect_s3gen = _stub_inspect_s3gen  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "probes", probes_pkg)
    monkeypatch.setitem(sys.modules, "probes.inspect_t3", t3_mod)
    monkeypatch.setitem(sys.modules, "probes.inspect_s3gen", s3gen_mod)

    base_dir = tmp_path / "chatterbox_base"
    base_dir.mkdir()
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    mock_t3 = _MockT3()
    mock_s3gen = _MockS3Gen()
    ref_gen = {"prompt_token": [1, 2, 3]}
    fake_tts = types.SimpleNamespace(
        t3=mock_t3,
        s3gen=mock_s3gen,
        conds=types.SimpleNamespace(gen=ref_gen),
    )
    fake_runner = types.SimpleNamespace(model=fake_tts)

    backend = ChatterboxWarmBackend(base_model_dir=base_dir, eval_models=[], device="cpu")
    backend._torch = torch
    backend._runner = fake_runner

    probe_out = tmp_path / "runs" / "probe_run"
    artifacts, summary = backend.probe(
        {
            "target": "both",
            "output_dir": str(probe_out),
            "seed": 1337,
            "seq_len": 16,
            "cache_format": "npz",
        }
    )

    assert Path(artifacts["probe_summary_json"]) == probe_out / "probe_summary.json"
    assert summary["t3"]["ok"] is True
    assert summary["s3gen"]["ok"] is True

    assert len(t3_calls) == 1
    assert t3_calls[0]["model"] is mock_t3
    assert t3_calls[0]["tokenizer_path"] == base_dir / "tokenizer.json"
    assert t3_calls[0]["output_dir"] == probe_out / "t3"
    assert t3_calls[0]["cache_format"] == "npz"

    assert len(s3gen_calls) == 1
    assert s3gen_calls[0]["model"] is mock_s3gen
    assert s3gen_calls[0]["output_dir"] == probe_out / "s3gen"
    pair = s3gen_calls[0]["contrast_pairs"][0]
    assert pair["a"].shape == (1, 16)
    assert pair["b"].shape == (1, 16)
    assert len(mock_s3gen.inference_calls) == 2
    assert all(c["ref_dict"] is ref_gen and c["finalize"] is True for c in mock_s3gen.inference_calls)

    # Verify deterministic synthetic S3Gen contrast pair for same seed
    backend.probe({"target": "s3gen", "output_dir": str(tmp_path / "runs" / "probe_run_2"), "seed": 1337, "seq_len": 16})
    pair2 = s3gen_calls[1]["contrast_pairs"][0]
    assert torch.equal(pair["a"], pair2["a"])
    assert torch.equal(pair["b"], pair2["b"])


