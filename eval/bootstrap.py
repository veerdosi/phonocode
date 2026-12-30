"""Deterministic paired bootstrap 95% confidence intervals (B=2000, seed=42)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_BOOTSTRAP_B = 2000
DEFAULT_BOOTSTRAP_SEED = 42


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute a deterministic percentile bootstrap confidence interval for a sample mean."""
    clean = np.asarray([float(v) for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    n = int(clean.size)
    if n == 0:
        return {
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "n": 0,
            "B": int(n_resamples),
            "seed": int(seed),
        }

    mean_val = float(np.mean(clean))
    if n == 1:
        return {
            "mean": mean_val,
            "ci_low": mean_val,
            "ci_high": mean_val,
            "n": 1,
            "B": int(n_resamples),
            "seed": int(seed),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = clean[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": mean_val,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": n,
        "B": int(n_resamples),
        "seed": int(seed),
    }


def paired_bootstrap_delta(
    candidate_by_id: Mapping[str, float | None],
    baseline_by_id: Mapping[str, float | None],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute deterministic paired bootstrap 95% CI for ``candidate - baseline`` aligned by ID."""
    common_ids = sorted(
        uid
        for uid in (set(candidate_by_id.keys()) & set(baseline_by_id.keys()))
        if candidate_by_id[uid] is not None
        and baseline_by_id[uid] is not None
        and not np.isnan(float(candidate_by_id[uid]))  # type: ignore[arg-type]
        and not np.isnan(float(baseline_by_id[uid]))  # type: ignore[arg-type]
    )
    n = len(common_ids)
    if n == 0:
        return {
            "candidate_mean": None,
            "baseline_mean": None,
            "delta_mean": None,
            "ci_low": None,
            "ci_high": None,
            "p_value_two_sided": None,
            "significant": False,
            "n_paired": 0,
            "B": int(n_resamples),
            "seed": int(seed),
        }

    cand_arr = np.asarray([float(candidate_by_id[uid]) for uid in common_ids], dtype=np.float64)  # type: ignore[arg-type]
    base_arr = np.asarray([float(baseline_by_id[uid]) for uid in common_ids], dtype=np.float64)  # type: ignore[arg-type]
    deltas = cand_arr - base_arr

    cand_mean = float(np.mean(cand_arr))
    base_mean = float(np.mean(base_arr))
    delta_mean = float(np.mean(deltas))

    if n == 1:
        return {
            "candidate_mean": cand_mean,
            "baseline_mean": base_mean,
            "delta_mean": delta_mean,
            "ci_low": delta_mean,
            "ci_high": delta_mean,
            "p_value_two_sided": 1.0 if delta_mean == 0.0 else 0.0,
            "significant": False,
            "n_paired": 1,
            "B": int(n_resamples),
            "seed": int(seed),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_deltas = deltas[idx].mean(axis=1)

    alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(boot_deltas, [alpha, 1.0 - alpha])
    p_le_zero = float(np.mean(boot_deltas <= 0.0))
    p_ge_zero = float(np.mean(boot_deltas >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))
    significant = bool(ci_low > 0.0 or ci_high < 0.0)

    return {
        "candidate_mean": cand_mean,
        "baseline_mean": base_mean,
        "delta_mean": delta_mean,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value_two_sided": p_two_sided,
        "significant": significant,
        "n_paired": n,
        "B": int(n_resamples),
        "seed": int(seed),
    }


def compute_milestone_bootstrap_summary(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]] | None,
    metrics: Sequence[str],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute overall and per-milestone bootstrap CIs and paired candidate - baseline deltas."""
    milestones = sorted({str(r["milestone"]) for r in candidate_rows if "milestone" in r})

    def _collect_by_id(
        rows: Sequence[Mapping[str, Any]],
        metric: str,
        milestone: str | None = None,
    ) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for row in rows:
            if milestone is not None and row.get("milestone") != milestone:
                continue
            uid = str(row["id"])
            val = row.get(metric)
            if isinstance(val, bool):
                out[uid] = 1.0 if val else 0.0
            elif val is None:
                out[uid] = None
            else:
                out[uid] = float(val)
        return out

    overall_ci: dict[str, Any] = {}
    per_milestone_ci: dict[str, dict[str, Any]] = {ms: {} for ms in milestones}

    for metric in metrics:
        all_vals = [
            v for v in _collect_by_id(candidate_rows, metric).values() if v is not None
        ]
        overall_ci[metric] = bootstrap_ci(all_vals, n_resamples=n_resamples, seed=seed, ci=ci)
        for ms in milestones:
            ms_vals = [
                v for v in _collect_by_id(candidate_rows, metric, milestone=ms).values()
                if v is not None
            ]
            per_milestone_ci[ms][metric] = bootstrap_ci(
                ms_vals, n_resamples=n_resamples, seed=seed, ci=ci
            )

    paired: dict[str, Any] | None = None
    if baseline_rows is not None:
        paired_overall: dict[str, Any] = {}
        paired_per_ms: dict[str, dict[str, Any]] = {ms: {} for ms in milestones}
        for metric in metrics:
            cand_map = _collect_by_id(candidate_rows, metric)
            base_map = _collect_by_id(baseline_rows, metric)
            paired_overall[metric] = paired_bootstrap_delta(
                cand_map, base_map, n_resamples=n_resamples, seed=seed, ci=ci
            )
            for ms in milestones:
                cand_ms = _collect_by_id(candidate_rows, metric, milestone=ms)
                base_ms = _collect_by_id(baseline_rows, metric, milestone=ms)
                paired_per_ms[ms][metric] = paired_bootstrap_delta(
                    cand_ms, base_ms, n_resamples=n_resamples, seed=seed, ci=ci
                )
        paired = {
            "overall": paired_overall,
            "per_milestone": paired_per_ms,
        }

    return {
        "overall": overall_ci,
        "per_milestone": per_milestone_ci,
        "paired_vs_baseline": paired,
    }
