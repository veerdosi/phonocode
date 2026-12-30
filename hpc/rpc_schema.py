"""Lustre JSON queue RPC schema, atomic file I/O, and config validators."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from phonocode.interfaces import RpcRequest, RpcResponse

RPC_SCHEMA_VERSION = "1.0"

VALID_TASKS = frozenset(
    {
        "synth",
        "eval_dev",
        "probe",
        "reload_weights",
        "shutdown",
    }
)

VALID_STATUSES = frozenset({"ok", "error"})

VALID_WORKER_STATES = frozenset(
    {
        "starting",
        "idle",
        "busy",
        "shutting_down",
        "exited",
    }
)

REQUIRED_MODEL_PIN_FILES = (
    "ve.safetensors",
    "t3_cfg.safetensors",
    "s3gen.safetensors",
    "tokenizer.json",
    "conds.pt",
)

REQUIRED_FORBIDDEN_PATTERNS = (
    "mtl_*",
    "t3_23lang*",
    "t3_mtl23ls_*",
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class RpcValidationError(ValueError):
    """Raised when an RPC request, response, or config violates schema rules."""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path | str, data: Mapping[str, Any]) -> Path:
    """Atomically write JSON to ``path`` via sibling ``.tmp`` + ``fsync`` + ``os.replace``.

    Uses a leading dot on the temporary filename (``.name.<pid>.<rand>.tmp``) so
    directory pollers watching for ``*.json`` never observe partial writes.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = target.parent / tmp_name
    serialized = json.dumps(dict(data), indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def read_json_file(path: Path | str) -> dict[str, Any]:
    """Read and decode a JSON object file."""
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    if not isinstance(obj, dict):
        raise RpcValidationError(f"Expected JSON object in {path}, got {type(obj).__name__}")
    return obj


def _validate_job_id(job_id: Any) -> str:
    if not isinstance(job_id, str) or not _SAFE_JOB_ID_RE.match(job_id):
        raise RpcValidationError(
            f"Invalid job_id {job_id!r}: must match {_SAFE_JOB_ID_RE.pattern}"
        )
    if ".." in job_id:
        raise RpcValidationError(f"Invalid job_id {job_id!r}: must not contain '..'")
    return job_id


def make_request(
    task: str,
    payload: Optional[dict[str, Any]] = None,
    job_id: Optional[str] = None,
    timeout_s: int = 900,
    schema_version: str = RPC_SCHEMA_VERSION,
) -> RpcRequest:
    """Create and validate an ``RpcRequest``."""
    if task not in VALID_TASKS:
        raise RpcValidationError(f"Unsupported task {task!r}; expected one of {sorted(VALID_TASKS)}")
    if job_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        job_id = f"{task}_{stamp}_{uuid.uuid4().hex[:8]}"
    _validate_job_id(job_id)
    if not isinstance(timeout_s, int) or isinstance(timeout_s, bool) or timeout_s <= 0:
        raise RpcValidationError(f"timeout_s must be a positive integer, got {timeout_s!r}")
    payload_dict = {} if payload is None else dict(payload)
    return RpcRequest(
        schema_version=schema_version,
        job_id=job_id,
        task=task,
        created_at=utc_now_iso(),
        timeout_s=timeout_s,
        payload=payload_dict,
    )


def parse_request(data: Mapping[str, Any]) -> RpcRequest:
    """Validate raw JSON dict and return an ``RpcRequest``."""
    if not isinstance(data, Mapping):
        raise RpcValidationError(f"RPC request must be a JSON object, got {type(data).__name__}")

    required = ("schema_version", "job_id", "task", "created_at")
    missing = [k for k in required if k not in data]
    if missing:
        raise RpcValidationError(f"RPC request missing required keys: {missing}")

    schema_version = data["schema_version"]
    if not isinstance(schema_version, str) or not schema_version:
        raise RpcValidationError(f"Invalid schema_version: {schema_version!r}")

    job_id = _validate_job_id(data["job_id"])

    task = data["task"]
    if not isinstance(task, str) or task not in VALID_TASKS:
        raise RpcValidationError(
            f"Unsupported task {task!r}; expected one of {sorted(VALID_TASKS)}"
        )

    created_at = data["created_at"]
    if not isinstance(created_at, str) or not created_at:
        raise RpcValidationError(f"Invalid created_at: {created_at!r}")

    timeout_s = data.get("timeout_s", 900)
    if not isinstance(timeout_s, int) or isinstance(timeout_s, bool) or timeout_s <= 0:
        raise RpcValidationError(f"Invalid timeout_s: {timeout_s!r}")

    payload = data.get("payload", {})
    if not isinstance(payload, dict):
        raise RpcValidationError(f"payload must be a JSON object, got {type(payload).__name__}")

    return RpcRequest(
        schema_version=schema_version,
        job_id=job_id,
        task=task,
        created_at=created_at,
        timeout_s=timeout_s,
        payload=payload,
    )


def make_response(
    *,
    job_id: str,
    status: str,
    started_at: str,
    finished_at: str,
    duration_s: float,
    pbs_job_id: Optional[str] = None,
    hostname: Optional[str] = None,
    gpu_name: Optional[str] = None,
    gpu_peak_mb: Optional[int] = None,
    artifacts: Optional[dict[str, Any]] = None,
    metrics: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
    schema_version: str = RPC_SCHEMA_VERSION,
) -> RpcResponse:
    """Create and validate an ``RpcResponse``."""
    if status not in VALID_STATUSES:
        raise RpcValidationError(f"Invalid status {status!r}; expected one of {sorted(VALID_STATUSES)}")
    return RpcResponse(
        schema_version=schema_version,
        job_id=job_id,
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=round(float(duration_s), 6),
        pbs_job_id=pbs_job_id,
        hostname=hostname,
        gpu_name=gpu_name,
        gpu_peak_mb=gpu_peak_mb,
        artifacts={} if artifacts is None else dict(artifacts),
        metrics={} if metrics is None else dict(metrics),
        error=error,
    )


def parse_response(data: Mapping[str, Any]) -> RpcResponse:
    """Validate raw JSON dict and return an ``RpcResponse``."""
    if not isinstance(data, Mapping):
        raise RpcValidationError(f"RPC response must be a JSON object, got {type(data).__name__}")

    required = ("schema_version", "job_id", "status", "started_at", "finished_at", "duration_s")
    missing = [k for k in required if k not in data]
    if missing:
        raise RpcValidationError(f"RPC response missing required keys: {missing}")

    status = data["status"]
    if status not in VALID_STATUSES:
        raise RpcValidationError(f"Invalid response status: {status!r}")

    return RpcResponse(
        schema_version=str(data["schema_version"]),
        job_id=str(data["job_id"]),
        status=str(status),
        started_at=str(data["started_at"]),
        finished_at=str(data["finished_at"]),
        duration_s=float(data["duration_s"]),
        pbs_job_id=data.get("pbs_job_id"),
        hostname=data.get("hostname"),
        gpu_name=data.get("gpu_name"),
        gpu_peak_mb=data.get("gpu_peak_mb"),
        artifacts=dict(data.get("artifacts", {}) or {}),
        metrics=dict(data.get("metrics", {}) or {}),
        error=data.get("error"),
    )


@dataclass
class WorkerStatus:
    """Heartbeat and lifecycle snapshot persisted to ``worker/status.json``."""

    PBS_JOBID: str
    exec_host: str
    heartbeat: str
    state: str
    idle_remaining_sec: float
    loaded_weights: str
    schema_version: str = RPC_SCHEMA_VERSION
    pid: int = field(default_factory=os.getpid)
    gpu_name: Optional[str] = None
    started_at: str = field(default_factory=utc_now_iso)
    last_activity_at: str = field(default_factory=utc_now_iso)
    idle_timeout_sec: float = 1800.0
    current_job_id: Optional[str] = None
    eval_models_loaded: list[str] = field(default_factory=list)
    jobs_completed: int = 0
    jobs_failed: int = 0
    exit_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        if self.state not in VALID_WORKER_STATES:
            raise RpcValidationError(
                f"Invalid worker state {self.state!r}; expected one of {sorted(VALID_WORKER_STATES)}"
            )
        data = asdict(self)
        data["idle_remaining_sec"] = round(max(0.0, float(self.idle_remaining_sec)), 3)
        data["idle_timeout_sec"] = round(float(self.idle_timeout_sec), 3)
        return data


def load_hpc_config(path: Path | str) -> dict[str, Any]:
    """Load ``config/hpc.yaml`` and validate required keys."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise RpcValidationError(f"Expected YAML mapping in {path}")
    errors = validate_hpc_config(cfg)
    if errors:
        raise RpcValidationError(f"Invalid HPC config ({path}): {'; '.join(errors)}")
    return cfg


def validate_hpc_config(cfg: Mapping[str, Any]) -> list[str]:
    """Return a list of schema violation messages for ``config/hpc.yaml``."""
    errors: list[str] = []
    required_top = (
        "host",
        "project_id",
        "queue",
        "resources",
        "walltime",
        "frozen_dir",
        "base_model_dir",
        "scratch_dir",
        "hf_cache_dir",
        "venv_dir",
        "modules",
        "worker",
        "eval_models",
    )
    for key in required_top:
        if key not in cfg:
            errors.append(f"missing top-level key '{key}'")

    worker = cfg.get("worker")
    if isinstance(worker, Mapping):
        for wkey in (
            "queue_dir",
            "inflight_dir",
            "results_dir",
            "status_file",
            "idle_timeout_sec",
            "poll_interval_sec",
            "heartbeat_interval_sec",
        ):
            if wkey not in worker:
                errors.append(f"missing worker.{wkey}")
    else:
        errors.append("worker must be a mapping")

    modules = cfg.get("modules")
    if not isinstance(modules, list) or not modules:
        errors.append("modules must be a non-empty list")

    eval_models = cfg.get("eval_models")
    if not isinstance(eval_models, list) or not eval_models:
        errors.append("eval_models must be a non-empty list")

    return errors


def load_model_pin(path: Path | str) -> dict[str, Any]:
    """Load ``config/model_pin.json`` and validate monolingual pin invariants."""
    pin = read_json_file(path)
    errors = validate_model_pin(pin)
    if errors:
        raise RpcValidationError(f"Invalid model pin ({path}): {'; '.join(errors)}")
    return pin


def validate_model_pin(pin: Mapping[str, Any]) -> list[str]:
    """Return a list of schema violation messages for ``config/model_pin.json``."""
    errors: list[str] = []
    if pin.get("repo_id") != "ResembleAI/chatterbox":
        errors.append(f"repo_id must be 'ResembleAI/chatterbox', got {pin.get('repo_id')!r}")

    files = pin.get("files")
    if not isinstance(files, list) or set(files) != set(REQUIRED_MODEL_PIN_FILES) or len(files) != 5:
        errors.append(
            f"files must contain exactly the 5 monolingual files {list(REQUIRED_MODEL_PIN_FILES)}, got {files!r}"
        )

    forbidden = pin.get("forbidden_patterns")
    if not isinstance(forbidden, list) or not set(REQUIRED_FORBIDDEN_PATTERNS).issubset(set(forbidden)):
        errors.append(
            f"forbidden_patterns must include {list(REQUIRED_FORBIDDEN_PATTERNS)}, got {forbidden!r}"
        )

    if isinstance(files, list) and isinstance(forbidden, list):
        for fname in files:
            for pat in forbidden:
                if fnmatch.fnmatch(fname, pat):
                    errors.append(f"pinned file {fname!r} matches forbidden pattern {pat!r}")

    commit_sha = pin.get("commit_sha")
    if commit_sha is not None and (not isinstance(commit_sha, str) or not commit_sha.strip()):
        errors.append(f"commit_sha must be null or a non-empty string, got {commit_sha!r}")

    sha256 = pin.get("sha256")
    if not isinstance(sha256, dict):
        errors.append("sha256 must be a JSON object")

    return errors
