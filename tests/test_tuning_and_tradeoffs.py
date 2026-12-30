"""Unit tests for Phase 8 Pareto frontier and ANOVA configuration importance."""

from __future__ import annotations

import pandas as pd
import pytest

from ragarena.analysis.tradeoffs import (
    anova_configuration_importance,
    compute_pareto_frontier,
    estimate_query_cost_usd_per_10k,
)


def test_pareto_frontier_exactness() -> None:
    recs = [
        {"pipeline": "fast_low", "ndcg@10": 0.40, "latency_p95_ms": 5.0},
        {"pipeline": "mid_good", "ndcg@10": 0.52, "latency_p95_ms": 40.0},
        {"pipeline": "dominated", "ndcg@10": 0.48, "latency_p95_ms": 60.0},
        {"pipeline": "slow_best", "ndcg@10": 0.56, "latency_p95_ms": 120.0},
    ]
    out = compute_pareto_frontier(recs)
    pareto_names = {r["pipeline"] for r in out if r["is_pareto"]}
    assert pareto_names == {"fast_low", "mid_good", "slow_best"}


def test_anova_importance_identifies_dominant_knob() -> None:
    rows = []
    for ds, ds_off in [("d1", 0.0), ("d2", 0.3)]:
        for ret, ret_eff in [("bm25", 0.0), ("bge", 0.25)]:
            for fus, fus_eff in [("none", 0.0), ("zscore", 0.05)]:
                for rr, rr_eff in [("none", 0.0), ("ce", 0.01)]:
                    rows.append(
                        {
                            "dataset": ds,
                            "retriever": ret,
                            "fusion": fus,
                            "reranker": rr,
                            "ndcg@10": 0.3 + ds_off + ret_eff + fus_eff + rr_eff,
                        }
                    )
    res = anova_configuration_importance(pd.DataFrame(rows))
    assert res["factors"][0]["knob"] == "retriever"
    assert res["factors"][0]["eta_sq_within_dataset"] > 0.80
    assert estimate_query_cost_usd_per_10k("lexical", 10.0) < estimate_query_cost_usd_per_10k("reranked", 100.0)
    assert estimate_query_cost_usd_per_10k("lexical", 10.0) == pytest.approx(0.00222, abs=1e-4)
