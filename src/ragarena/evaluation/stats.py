"""Statistical evaluation: bootstrap CIs, paired tests, Holm correction, effect sizes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as scipy_stats


@dataclass(frozen=True)
class BootstrapCI:
    """Mean estimate with non-parametric percentile bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    std_err: float
    n: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def bootstrap_ci(
    scores: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute vectorized non-parametric bootstrap confidence interval for the mean."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, std_err=0.0, n=0)
    mean_val = float(arr.mean())
    if n == 1:
        return BootstrapCI(mean=mean_val, ci_low=mean_val, ci_high=mean_val, std_err=0.0, n=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return BootstrapCI(
        mean=mean_val,
        ci_low=float(low),
        ci_high=float(high),
        std_err=float(boot_means.std(ddof=1)),
        n=n,
    )


def paired_bootstrap_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap hypothesis test for H0: mean(B - A) == 0.

    Returns mean delta (B - A), bootstrap CI of delta, and two-sided p-value
    computed via centered bootstrap shift test (Hall & Wilson, 1991).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have same length ({len(a)} != {len(b)})")
    n = len(a)
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    diff = b - a
    obs_delta = float(diff.mean())
    if np.allclose(diff, 0.0):
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_deltas = diff[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot_deltas, [alpha, 1.0 - alpha])

    # Centered null distribution
    centered = diff - obs_delta
    null_deltas = centered[idx].mean(axis=1)
    p_value = float((np.sum(np.abs(null_deltas) >= abs(obs_delta)) + 1) / (n_resamples + 1))

    return {
        "delta": obs_delta,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": min(1.0, p_value),
    }


def wilcoxon_paired_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on paired per-query scores."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have same length ({len(a)} != {len(b)})")
    diff = b - a
    non_zero = diff[np.abs(diff) > 1e-12]
    if len(non_zero) == 0:
        return {"statistic": 0.0, "p_value": 1.0}
    stat, pval = scipy_stats.wilcoxon(non_zero, alternative="two-sided")
    return {"statistic": float(stat), "p_value": float(pval)}


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_effect_sizes(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute paired Cohen's d_z and non-parametric Cliff's delta (B vs A)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = b - a
    std = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = float(diff.mean() / std) if std > 1e-12 else 0.0

    # Exact Cliff's delta for B vs A
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        cliffs_delta = 0.0
    else:
        cmp = b[:, None] - a[None, :]
        gt = float(np.sum(cmp > 1e-12))
        lt = float(np.sum(cmp < -1e-12))
        cliffs_delta = (gt - lt) / (n_a * n_b)

    return {"cohens_dz": cohens_dz, "cliffs_delta": cliffs_delta}


def win_tie_loss(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    tol: float = 1e-9,
) -> dict[str, int]:
    """Count per-query wins (B > A), ties (|B - A| <= tol), and losses (B < A)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = b - a
    wins = int(np.sum(diff > tol))
    losses = int(np.sum(diff < -tol))
    ties = int(len(diff) - wins - losses)
    return {"wins_b": wins, "ties": ties, "losses_b": losses}


def compare_systems(
    per_query_a: Mapping[str, float],
    per_query_b: Mapping[str, float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Align two systems by query ID and run full paired statistical comparison (B vs A)."""
    qids = sorted(set(per_query_a.keys()) & set(per_query_b.keys()))
    a = np.array([per_query_a[q] for q in qids], dtype=np.float64)
    b = np.array([per_query_b[q] for q in qids], dtype=np.float64)

    boot = paired_bootstrap_test(a, b, n_resamples=n_resamples, seed=seed)
    wilc = wilcoxon_paired_test(a, b)
    eff = paired_effect_sizes(a, b)
    wtl = win_tie_loss(a, b)

    return {
        "n_queries": len(qids),
        "mean_a": float(a.mean()) if len(a) else 0.0,
        "mean_b": float(b.mean()) if len(b) else 0.0,
        "delta": boot["delta"],
        "delta_ci_low": boot["ci_low"],
        "delta_ci_high": boot["ci_high"],
        "p_bootstrap": boot["p_value"],
        "p_wilcoxon": wilc["p_value"],
        "cohens_dz": eff["cohens_dz"],
        "cliffs_delta": eff["cliffs_delta"],
        **wtl,
    }
