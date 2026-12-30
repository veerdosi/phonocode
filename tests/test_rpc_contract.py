"""Dry-run local tests for Option B warm-worker JSON RPC contract, configs, and scripts."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any

import pytest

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
    InMemoryMockBackend,
    WarmWorker,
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
    assert cfg["walltime"] == "04:00:00"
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
        "ai4bharat/indicwav2vec-hindi",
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
    assert pin["commit_sha"] is None
    assert pin["sha256"] == {}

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
    assert "ssh -O check aspire2a" in common_txt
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
    assert "#PBS -l walltime=04:00:00" in worker_pbs_txt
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
        assert read_json_file(dirs["status_file"])["loaded_weights"] == edited_weights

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

