"""Stdlib-only shared interfaces across PhonoCode worktrees."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class DecodingConfig:
    """Locked deterministic decoding hyperparameters for Chatterbox inference."""

    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    seed: int = 1337
    temperature: float = 0.8
    top_p: float = 1.0
    min_p: float = 0.05
    repetition_penalty: float = 1.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromptItem:
    """Single prompt entry from the disjoint development suite."""

    id: str
    milestone: str
    text: str
    devanagari_ref: Optional[str] = None
    target_phenomena: tuple[str, ...] = ()
    expected_ipa_targets: tuple[str, ...] = ()
    homograph_pair: Optional[dict[str, Any]] = None
    listening_cue: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["target_phenomena"] = list(self.target_phenomena)
        data["expected_ipa_targets"] = list(self.expected_ipa_targets)
        return data


@dataclass(frozen=True)
class WeightDeltaSpec:
    """Metadata describing a zero-gradient weight-space edit or matched control."""

    name: str
    target_modules: tuple[str, ...]
    param_count: int
    frobenius_norm: float
    delta_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        return data


@dataclass(frozen=True)
class ConstraintReport:
    """Result of validating monolingual checkpoint, hash, and WSP constraints."""

    passed: bool
    base_dir: str
    edited_dir: str
    checked_files: tuple[str, ...]
    violations: tuple[str, ...]
    sha256_verified: bool = False
    ast_verified: bool = False
    changed_param_count: int = 0
    sparsity_ratio: float = 0.0
    layer_norms: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["checked_files"] = list(self.checked_files)
        data["violations"] = list(self.violations)
        return data


@dataclass(frozen=True)
class RpcRequest:
    """Option B Lustre JSON queue RPC request."""

    schema_version: str
    job_id: str
    task: str
    created_at: str
    timeout_s: int = 900
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RpcResponse:
    """Option B Lustre JSON queue RPC response."""

    schema_version: str
    job_id: str
    status: str
    started_at: str
    finished_at: str
    duration_s: float
    pbs_job_id: Optional[str] = None
    hostname: Optional[str] = None
    gpu_name: Optional[str] = None
    gpu_peak_mb: Optional[int] = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
