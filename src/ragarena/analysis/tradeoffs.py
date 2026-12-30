"""Pareto frontier extraction and ANOVA / permutation configuration-importance decomposition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols


def compute_pareto_frontier(
    records: Sequence[dict[str, Any]],
    *,
    quality_col: str = "ndcg@10",
    cost_col: str = "latency_p95_ms",
) -> list[dict[str, Any]]:
    """Identify non-dominated pipelines maximizing ``quality_col`` while minimizing ``cost_col``."""
    out: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        q_i = float(rec[quality_col])
        c_i = float(rec[cost_col])
        dominated = False
        for j, other in enumerate(records):
            if i == j:
                continue
            q_j = float(other[quality_col])
            c_j = float(other[cost_col])
            if q_j >= q_i and c_j <= c_i and (q_j > q_i or c_j < c_i):
                dominated = True
                break
        item = dict(rec)
        item["is_pareto"] = not dominated
        out.append(item)
    return out


def anova_configuration_importance(
    grid_df: pd.DataFrame,
    *,
    target: str = "ndcg@10",
    factors: Sequence[str] = ("retriever", "fusion", "reranker"),
    control_dataset: bool = True,
) -> dict[str, Any]:
    """Compute Type-II ANOVA variance explained (eta^2 and partial eta^2) for RAG design knobs.

    When ``control_dataset=True``, fits `target ~ C(dataset) + C(factor_1) + ...` and computes
    both total variance share and **within-dataset variance share** (removing dataset difficulty
    so each knob's true design impact is directly comparable).
    """
    df = grid_df.copy()
    df["_y"] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=["_y"])

    rhs_terms = ([f"C({f})" for f in factors] if not control_dataset else ["C(dataset)"] + [f"C({f})" for f in factors])
    formula = "_y ~ " + " + ".join(rhs_terms)
    model = ols(formula, data=df).fit()
    anova_tbl = sm.stats.anova_lm(model, typ=2)

    total_ss = float(anova_tbl["sum_sq"].sum())
    ds_ss = float(anova_tbl.loc["C(dataset)", "sum_sq"]) if control_dataset and "C(dataset)" in anova_tbl.index else 0.0
    within_ds_ss = max(1e-12, total_ss - ds_ss)
    resid_ss = float(anova_tbl.loc["Residual", "sum_sq"])

    rows: list[dict[str, Any]] = []
    for f in factors:
        term = f"C({f})"
        ss = float(anova_tbl.loc[term, "sum_sq"]) if term in anova_tbl.index else 0.0
        f_stat = float(anova_tbl.loc[term, "F"]) if term in anova_tbl.index else 0.0
        p_val = float(anova_tbl.loc[term, "PR(>F)"]) if term in anova_tbl.index else 1.0
        rows.append(
            {
                "knob": f,
                "sum_sq": round(ss, 6),
                "eta_sq_total": round(ss / max(1e-12, total_ss), 5),
                "eta_sq_within_dataset": round(ss / within_ds_ss, 5),
                "partial_eta_sq": round(ss / max(1e-12, ss + resid_ss), 5),
                "f_stat": round(f_stat, 3),
                "p_value": round(p_val, 6),
            }
        )
    rows.sort(key=lambda r: -r["eta_sq_within_dataset"])
    return {
        "target": target,
        "r_squared": round(float(model.rsquared), 5),
        "n_configs": len(df),
        "dataset_variance_share": round(ds_ss / max(1e-12, total_ss), 5),
        "residual_within_dataset_share": round(resid_ss / within_ds_ss, 5),
        "factors": rows,
    }


def estimate_query_cost_usd_per_10k(
    family: str,
    latency_p95_ms: float,
    *,
    gpu_hourly_usd: float = 0.50,
    cpu_hourly_usd: float = 0.08,
) -> float:
    """Transparent compute-cost estimate (USD per 10,000 queries) from measured query latency.

    Lexical pipelines run on CPU ($0.08/hr); dense/hybrid/reranked/finetuned pipelines
    run neural inference on a single entry-level GPU ($0.50/hr, e.g., T4/RTX-4050 class).
    """
    rate = cpu_hourly_usd if family == "lexical" else gpu_hourly_usd
    hours_per_10k = (10_000.0 * (latency_p95_ms / 1000.0)) / 3600.0
    return round(hours_per_10k * rate, 5)
