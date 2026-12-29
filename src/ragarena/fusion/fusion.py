"""Hybrid retrieval fusion: Reciprocal Rank Fusion (RRF) and normalized weighted score fusion."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from ragarena.evaluation.retrieval_metrics import sort_run_scores

NormMethod = Literal["minmax", "zscore"]


def reciprocal_rank_fusion(
    runs: Sequence[Mapping[str, Mapping[str, float]]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int = 100,
) -> tuple[dict[str, dict[str, float]], float]:
    """Combine multiple retrieval runs via Reciprocal Rank Fusion.

    Score(d) = sum_m w_m / (k + rank_m(d)), with 1-indexed ranks.
    Returns (fused_run, mean_fusion_overhead_ms).
    """
    if not runs:
        return {}, 0.0
    w = list(weights) if weights is not None else [1.0] * len(runs)
    if len(w) != len(runs):
        raise ValueError("weights length must match runs length")

    all_qids = sorted({qid for r in runs for qid in r})
    fused: dict[str, dict[str, float]] = {}
    t0 = time.perf_counter()

    for qid in all_qids:
        scores: dict[str, float] = defaultdict(float)
        for run, weight in zip(runs, w, strict=True):
            q_scores = run.get(qid)
            if not q_scores:
                continue
            ranked = sort_run_scores(q_scores)
            for rank, doc_id in enumerate(ranked, start=1):
                scores[doc_id] += weight / (k + rank)

        pairs = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        fused[qid] = dict(pairs)

    mean_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(all_qids))
    return fused, mean_ms


def _normalize_query_scores(scores: Mapping[str, float], method: NormMethod) -> dict[str, float]:
    if not scores:
        return {}
    vals = np.fromiter((float(v) for v in scores.values()), dtype=np.float64)
    if method == "minmax":
        lo = float(vals.min())
        hi = float(vals.max())
        span = hi - lo
        if span <= 1e-12:
            return {d: 1.0 for d in scores}
        return {d: (float(v) - lo) / span for d, v in scores.items()}

    # z-score normalization shifted via sigmoid-free linear standardization (missing -> -2.0)
    mu = float(vals.mean())
    sigma = float(vals.std())
    if sigma <= 1e-12:
        return {d: 0.0 for d in scores}
    return {d: (float(v) - mu) / sigma for d, v in scores.items()}


def weighted_score_fusion(
    run_a: Mapping[str, Mapping[str, float]],
    run_b: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = 0.5,
    norm: NormMethod = "minmax",
    top_k: int = 100,
) -> tuple[dict[str, dict[str, float]], float]:
    """Linearly interpolate two retrieval runs after per-query score normalization.

    Score(d) = alpha * norm(run_a[d]) + (1 - alpha) * norm(run_b[d]).
    """
    all_qids = sorted(set(run_a.keys()) | set(run_b.keys()))
    fused: dict[str, dict[str, float]] = {}
    t0 = time.perf_counter()
    missing_val = 0.0 if norm == "minmax" else -2.0

    for qid in all_qids:
        na = _normalize_query_scores(run_a.get(qid, {}), method=norm)
        nb = _normalize_query_scores(run_b.get(qid, {}), method=norm)
        docs = set(na.keys()) | set(nb.keys())
        combined = {
            d: alpha * na.get(d, missing_val) + (1.0 - alpha) * nb.get(d, missing_val)
            for d in docs
        }
        pairs = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        fused[qid] = dict(pairs)

    mean_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(all_qids))
    return fused, mean_ms
