"""Phase 9: Train & evaluate Learned Query Routers (Ridge, LightGBM, MLP) vs Best Single vs Oracle.

Includes:
  - In-domain evaluation (train on pooled 5-dataset dev, test on held-out 5-dataset test)
  - Latency-penalty Pareto sweep (lambda in [0, 0.005, 0.015, 0.03, 0.06, 0.12])
  - Leave-One-Dataset-Out (LODO) cross-dataset generalization across all 5 benchmarks
  - 2D UMAP projection of test queries colored by oracle & routed strategy (for Router Lab UI)
  - Compact text-only LightGBM router artifact (artifacts/router_model.joblib, < 1 MB) for live UI inference
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.data.loaders import load_dataset
from ragarena.evaluation import bootstrap_ci, evaluate_run, paired_bootstrap_test
from ragarena.router.router import (
    STAGE1_FEATURE_NAMES,
    STRATEGIES,
    STRATEGY_LABELS,
    TEXT_FEATURE_NAMES,
    MLPUtilityRouter,
    MultiOutputUtilityRouter,
    evaluate_routing_choices,
    extract_stage1_features,
    extract_text_features,
    select_strategy_with_penalty,
)
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.phase9")

DATASETS = ["scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper"]
RUNS_DIR = Path("data/processed/runs")
EMB_DIR = Path("data/processed/embeddings")
OUT_DIR = Path("results/router")
FIGURES_DIR = Path("results/figures")
ARTIFACTS_DIR = Path("artifacts")


def _load_split_matrix(dataset: str, split: str) -> dict[str, Any]:
    bundle = load_dataset(dataset)
    qrels = bundle.qrels[split]
    queries = bundle.queries[split]

    qids = json.loads((EMB_DIR / dataset / f"dense_bge_small_{split}_qids.json").read_text(encoding="utf-8"))
    embs = np.load(EMB_DIR / dataset / f"dense_bge_small_{split}_queries.npy").astype(np.float32)

    runs = {
        s: json.loads((RUNS_DIR / dataset / split / f"{s}.json").read_text(encoding="utf-8"))
        for s in STRATEGIES
    }
    per_q = {s: evaluate_run(qrels, runs[s], ks=(10,))[1]["ndcg@10"] for s in STRATEGIES}

    text_feats = np.vstack([extract_text_features(queries[qid].text) for qid in qids])
    s1_feats = np.vstack(
        [extract_stage1_features(runs["bm25_default"].get(qid, {}), runs["dense_bge_small"].get(qid, {})) for qid in qids]
    )
    y_q = np.array([[per_q[s].get(qid, 0.0) for s in STRATEGIES] for qid in qids], dtype=np.float32)

    return {
        "dataset": dataset,
        "qids": qids,
        "texts": [queries[qid].text for qid in qids],
        "allow_text": bundle.allow_text_redistribution,
        "text_x": text_feats,
        "tab_x": np.hstack([text_feats, s1_feats]),
        "embs": embs,
        "y": y_q,
    }


def _plot_router_figures(
    pareto_df: pd.DataFrame,
    umap_points: list[dict[str, Any]],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Router quality vs latency curve vs single strategies & oracle
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    lgb_curve = pareto_df[pareto_df["model"] == "lightgbm"].sort_values("mean_latency_ms")
    ridge_curve = pareto_df[pareto_df["model"] == "ridge"].sort_values("mean_latency_ms")
    mlp_curve = pareto_df[pareto_df["model"] == "mlp"].sort_values("mean_latency_ms")

    ax.plot(lgb_curve["mean_latency_ms"], lgb_curve["ndcg@10"], marker="o", lw=2.2, color="#14b8a6", label="LightGBM Router (λ sweep)")
    ax.plot(ridge_curve["mean_latency_ms"], ridge_curve["ndcg@10"], marker="s", lw=1.6, linestyle="--", color="#2563eb", label="Ridge Router (λ sweep)")
    ax.plot(mlp_curve["mean_latency_ms"], mlp_curve["ndcg@10"], marker="^", lw=1.6, linestyle=":", color="#8b5cf6", label="MLP Router (λ sweep)")

    singles = pareto_df[pareto_df["model"] == "single_strategy"]
    for _, r in singles.iterrows():
        ax.scatter(r["mean_latency_ms"], r["ndcg@10"], s=110, color="#111827", zorder=5)
        ax.annotate(str(r["label"]), (r["mean_latency_ms"], r["ndcg@10"]), xytext=(6, -12), textcoords="offset points", fontsize=8.5)

    oracle_y = float(lgb_curve["oracle_ndcg@10"].iloc[0])
    ax.axhline(oracle_y, color="#ef4444", linestyle="--", lw=1.2, alpha=0.8, label=f"Per-Query Oracle ({oracle_y:.4f})")
    ax.set_xlabel("Mean Routed p95 Latency (ms/query)")
    ax.set_ylabel("Pooled Test nDCG@10 (3,643 Queries)")
    ax.set_title("Phase 9 Learned Query Router: Quality vs. Latency Frontier")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "router_comparison.png")
    fig.savefig(FIGURES_DIR / "router_comparison.png")
    plt.close(fig)

    # 2. UMAP scatter colored by predicted router strategy
    if umap_points:
        strat_colors = {
            "bm25_default": "#d97706",
            "dense_bge_small": "#2563eb",
            "hybrid_zscore_bge": "#10b981",
            "hybrid_rrf_bge_rerank": "#8b5cf6",
        }
        fig, ax = plt.subplots(figsize=(8.2, 5.4))
        for s in STRATEGIES:
            pts = [p for p in umap_points if p["routed_strategy"] == s]
            if not pts:
                continue
            ax.scatter(
                [p["x"] for p in pts],
                [p["y"] for p in pts],
                s=16,
                alpha=0.65,
                color=strat_colors[s],
                label=f"{STRATEGY_LABELS[s]} (n={len(pts)})",
            )
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.set_title("Query Space UMAP Colored by Learned LightGBM Router Decision")
        ax.legend(frameon=False, markerscale=1.8)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "router_umap.png")
        fig.savefig(FIGURES_DIR / "router_umap.png")
        plt.close(fig)


def main() -> None:
    set_global_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read measured mean p95 latencies per strategy from Phase 8 leaderboard
    lb = pd.read_csv("results/leaderboard.csv")
    strat_latencies = [
        float(lb[lb["pipeline"] == s]["latency_p95_ms"].mean()) for s in STRATEGIES
    ]
    logger.info("Candidate strategies & mean p95 latencies: %s", dict(zip(STRATEGIES, [round(x, 1) for x in strat_latencies], strict=True)))

    dev_parts = {ds: _load_split_matrix(ds, "dev") for ds in DATASETS}
    test_parts = {ds: _load_split_matrix(ds, "test") for ds in DATASETS}

    x_dev = np.vstack([dev_parts[ds]["tab_x"] for ds in DATASETS])
    tx_dev = np.vstack([dev_parts[ds]["text_x"] for ds in DATASETS])
    e_dev = np.vstack([dev_parts[ds]["embs"] for ds in DATASETS])
    y_dev = np.vstack([dev_parts[ds]["y"] for ds in DATASETS])

    x_test = np.vstack([test_parts[ds]["tab_x"] for ds in DATASETS])
    tx_test = np.vstack([test_parts[ds]["text_x"] for ds in DATASETS])
    e_test = np.vstack([test_parts[ds]["embs"] for ds in DATASETS])
    y_test = np.vstack([test_parts[ds]["y"] for ds in DATASETS])
    ds_test_labels = [ds for ds in DATASETS for _ in test_parts[ds]["qids"]]

    tab_names = list(TEXT_FEATURE_NAMES) + list(STAGE1_FEATURE_NAMES)
    best_single_idx = int(np.argmax(y_test.mean(axis=0)))
    logger.info(
        "Pooled dev=%d queries, test=%d queries | Best single on test: %s (%.4f) | Oracle: %.4f",
        len(y_dev),
        len(y_test),
        STRATEGIES[best_single_idx],
        float(y_test[:, best_single_idx].mean()),
        float(y_test.max(axis=1).mean()),
    )

    # 1. Train 3 full routers + 1 text-only live UI router on dev ONLY
    ridge_router = MultiOutputUtilityRouter("ridge", n_pca=24, seed=42).fit(
        x_dev, y_dev, embs=e_dev, tab_feature_names=tab_names
    )
    lgb_router = MultiOutputUtilityRouter("lightgbm", n_pca=24, seed=42).fit(
        x_dev, y_dev, embs=e_dev, tab_feature_names=tab_names
    )
    mlp_router = MLPUtilityRouter(hidden_dim=128, epochs=30, lr=1e-3, seed=42).fit(
        x_dev, e_dev, y_dev
    )
    text_only_router = MultiOutputUtilityRouter("lightgbm", n_pca=0, seed=42).fit(
        tx_dev, y_dev, embs=None, tab_feature_names=TEXT_FEATURE_NAMES
    )

    # Save tiny live UI router artifact (< 1 MB)
    joblib.dump(
        {
            "router": text_only_router,
            "strategies": list(STRATEGIES),
            "strategy_labels": STRATEGY_LABELS,
            "strategy_latencies_ms": [round(x, 2) for x in strat_latencies],
            "feature_names": list(TEXT_FEATURE_NAMES),
        },
        ARTIFACTS_DIR / "router_model.joblib",
        compress=3,
    )

    preds_map = {
        "ridge": ridge_router.predict_quality(x_test, embs=e_test),
        "lightgbm": lgb_router.predict_quality(x_test, embs=e_test),
        "mlp": mlp_router.predict_quality(x_test, e_test),
        "lightgbm_text_only": text_only_router.predict_quality(tx_test, embs=None),
    }

    # 2. Evaluate across latency penalty lambda sweep
    lambdas = [0.0, 0.005, 0.015, 0.03, 0.06, 0.12]
    pareto_rows: list[dict[str, Any]] = []
    headline_models: dict[str, Any] = {}

    # Add single-strategy reference points
    for s_idx, s_name in enumerate(STRATEGIES):
        chosen = np.full(len(y_test), s_idx, dtype=int)
        ev = evaluate_routing_choices(chosen, y_test, strat_latencies, best_single_idx=best_single_idx)
        ci = bootstrap_ci(ev["per_query_ndcg"], seed=42)
        pareto_rows.append(
            {
                "model": "single_strategy",
                "label": STRATEGY_LABELS[s_name],
                "lambda": 0.0,
                "ndcg@10": ev["ndcg@10"],
                "ci_low": round(ci.ci_low, 5),
                "ci_high": round(ci.ci_high, 5),
                "oracle_ndcg@10": ev["oracle_ndcg@10"],
                "delta_vs_best_single": ev["delta_vs_best_single"],
                "regret_vs_oracle": ev["regret_vs_oracle"],
                "mean_latency_ms": ev["mean_latency_ms"],
                "latency_savings_vs_rerank_pct": ev["latency_savings_vs_rerank_pct"],
            }
        )

    best_single_pq = y_test[:, best_single_idx]
    for m_name, preds in preds_map.items():
        for lam in lambdas:
            chosen = select_strategy_with_penalty(preds, strat_latencies, latency_lambda=lam)
            ev = evaluate_routing_choices(chosen, y_test, strat_latencies, best_single_idx=best_single_idx)
            ci = bootstrap_ci(ev["per_query_ndcg"], seed=42)
            p_test = paired_bootstrap_test(best_single_pq, ev["per_query_ndcg"], seed=42)
            row = {
                "model": m_name,
                "label": f"{m_name} (λ={lam})",
                "lambda": lam,
                "ndcg@10": ev["ndcg@10"],
                "ci_low": round(ci.ci_low, 5),
                "ci_high": round(ci.ci_high, 5),
                "oracle_ndcg@10": ev["oracle_ndcg@10"],
                "delta_vs_best_single": ev["delta_vs_best_single"],
                "p_vs_best_single": round(p_test["p_value"], 5),
                "regret_vs_oracle": ev["regret_vs_oracle"],
                "oracle_gap_closed_pct": ev["oracle_gap_closed_pct"],
                "mean_latency_ms": ev["mean_latency_ms"],
                "latency_savings_vs_rerank_pct": ev["latency_savings_vs_rerank_pct"],
                "strategy_distribution": ev["strategy_distribution"],
            }
            pareto_rows.append(row)
            if lam in (0.0, 0.015):
                headline_models[f"{m_name}_lam{lam}"] = row

    # Per-dataset breakdown for LightGBM (lambda=0.0 and lambda=0.015)
    lgb_chosen_0 = select_strategy_with_penalty(preds_map["lightgbm"], strat_latencies, latency_lambda=0.0)
    lgb_chosen_bal = select_strategy_with_penalty(preds_map["lightgbm"], strat_latencies, latency_lambda=0.015)
    per_ds_router: list[dict[str, Any]] = []
    offset = 0
    for ds in DATASETS:
        n_q = len(test_parts[ds]["qids"])
        sub_y = y_test[offset : offset + n_q]
        sub_c0 = lgb_chosen_0[offset : offset + n_q]
        sub_cb = lgb_chosen_bal[offset : offset + n_q]
        offset += n_q
        ds_best_s = int(np.argmax(sub_y.mean(axis=0)))
        ev0 = evaluate_routing_choices(sub_c0, sub_y, strat_latencies, best_single_idx=ds_best_s)
        evb = evaluate_routing_choices(sub_cb, sub_y, strat_latencies, best_single_idx=ds_best_s)
        per_ds_router.append(
            {
                "dataset": ds,
                "best_single_strategy": STRATEGIES[ds_best_s],
                "best_single_ndcg@10": ev0["best_single_ndcg@10"],
                "oracle_ndcg@10": ev0["oracle_ndcg@10"],
                "router_quality_ndcg@10": ev0["ndcg@10"],
                "router_quality_latency_ms": ev0["mean_latency_ms"],
                "router_balanced_ndcg@10": evb["ndcg@10"],
                "router_balanced_latency_ms": evb["mean_latency_ms"],
                "routed_dist_quality": ev0["strategy_distribution"],
            }
        )

    # 3. Leave-One-Dataset-Out (LODO) cross-dataset generalization
    logger.info("=== Running Leave-One-Dataset-Out (LODO) Cross-Dataset Router Generalization ===")
    lodo_rows: list[dict[str, Any]] = []
    for held_out in DATASETS:
        train_ds = [d for d in DATASETS if d != held_out]
        x_tr = np.vstack([dev_parts[d]["tab_x"] for d in train_ds])
        e_tr = np.vstack([dev_parts[d]["embs"] for d in train_ds])
        y_tr = np.vstack([dev_parts[d]["y"] for d in train_ds])

        lodo_lgb = MultiOutputUtilityRouter("lightgbm", n_pca=24, seed=42).fit(x_tr, y_tr, embs=e_tr)
        p_ho = lodo_lgb.predict_quality(test_parts[held_out]["tab_x"], embs=test_parts[held_out]["embs"])
        c_ho = select_strategy_with_penalty(p_ho, strat_latencies, latency_lambda=0.0)
        y_ho = test_parts[held_out]["y"]
        ds_best = int(np.argmax(y_ho.mean(axis=0)))
        ev_ho = evaluate_routing_choices(c_ho, y_ho, strat_latencies, best_single_idx=ds_best)
        lodo_rows.append(
            {
                "held_out_dataset": held_out,
                "best_single_strategy": STRATEGIES[ds_best],
                "best_single_ndcg@10": ev_ho["best_single_ndcg@10"],
                "lodo_router_ndcg@10": ev_ho["ndcg@10"],
                "delta_vs_best_single": ev_ho["delta_vs_best_single"],
                "oracle_ndcg@10": ev_ho["oracle_ndcg@10"],
                "mean_latency_ms": ev_ho["mean_latency_ms"],
                "strategy_distribution": ev_ho["strategy_distribution"],
            }
        )
        logger.info(
            "  LODO %-10s | best_single=%.4f (%s) | router=%.4f (Δ=%+.4f) | oracle=%.4f | lat=%.1fms",
            held_out,
            ev_ho["best_single_ndcg@10"],
            STRATEGIES[ds_best],
            ev_ho["ndcg@10"],
            ev_ho["delta_vs_best_single"],
            ev_ho["oracle_ndcg@10"],
            ev_ho["mean_latency_ms"],
        )

    # 4. 2D UMAP projection of 1,200 stratified test queries for Router Lab UI
    logger.info("=== Computing 2D UMAP projection of test queries ===")
    import umap

    rng = np.random.default_rng(42)
    sample_indices: list[int] = []
    offset = 0
    for ds in DATASETS:
        n_q = len(test_parts[ds]["qids"])
        take = min(240, n_q)
        chosen_local = rng.choice(n_q, size=take, replace=False)
        sample_indices.extend([offset + int(i) for i in chosen_local])
        offset += n_q

    sub_embs = e_test[sample_indices]
    reducer = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.15, metric="cosine", random_state=42)
    coords = reducer.fit_transform(sub_embs)

    # Flat lookup for qid & licence-safe preview text
    flat_qids = [qid for ds in DATASETS for qid in test_parts[ds]["qids"]]
    flat_texts = [
        (txt[:160] if test_parts[ds]["allow_text"] else f"[{ds.upper()} query {qid}]")
        for ds in DATASETS
        for qid, txt in zip(test_parts[ds]["qids"], test_parts[ds]["texts"], strict=True)
    ]

    umap_points: list[dict[str, Any]] = []
    for pt_i, g_idx in enumerate(sample_indices):
        oracle_s = STRATEGIES[int(np.argmax(y_test[g_idx]))]
        routed_s = STRATEGIES[int(lgb_chosen_0[g_idx])]
        umap_points.append(
            {
                "query_id": flat_qids[g_idx],
                "dataset": ds_test_labels[g_idx],
                "label": flat_texts[g_idx],
                "x": round(float(coords[pt_i, 0]), 4),
                "y": round(float(coords[pt_i, 1]), 4),
                "oracle_strategy": oracle_s,
                "routed_strategy": routed_s,
                "oracle_ndcg": round(float(y_test[g_idx].max()), 4),
                "routed_ndcg": round(float(y_test[g_idx, lgb_chosen_0[g_idx]]), 4),
            }
        )

    feat_imp = lgb_router.feature_importances()

    # Save all Phase 9 results
    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.drop(columns=["strategy_distribution"], errors="ignore").to_csv(
        OUT_DIR / "router_pareto.csv", index=False
    )
    pd.DataFrame(lodo_rows).drop(columns=["strategy_distribution"], errors="ignore").to_csv(
        OUT_DIR / "lodo_generalization.csv", index=False
    )
    (OUT_DIR / "feature_importance.json").write_text(json.dumps(feat_imp, indent=2), encoding="utf-8")
    (OUT_DIR / "umap_queries.json").write_text(json.dumps(umap_points, indent=2), encoding="utf-8")
    (OUT_DIR / "router_results.json").write_text(
        json.dumps(
            {
                "strategies": list(STRATEGIES),
                "strategy_labels": STRATEGY_LABELS,
                "strategy_latencies_ms": [round(x, 2) for x in strat_latencies],
                "n_dev_train": int(len(y_dev)),
                "n_test_eval": int(len(y_test)),
                "best_single_overall": STRATEGIES[best_single_idx],
                "headline_models": headline_models,
                "per_dataset": per_ds_router,
                "lodo_generalization": lodo_rows,
                "top_features": feat_imp[:15],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _plot_router_figures(pareto_df, umap_points)
    with mlflow_run("ragarena", "phase9_router", params={"n_dev": len(y_dev), "n_test": len(y_test)}) as mlf:
        if mlf is not None:
            mlf.log_metric("lgb_router_lam0_ndcg10", float(headline_models["lightgbm_lam0.0"]["ndcg@10"]))
            mlf.log_metric("lgb_router_lam0_latency_ms", float(headline_models["lightgbm_lam0.0"]["mean_latency_ms"]))

    print("\n=== PHASE 9 ROUTER HEADLINE RESULTS (3,643 POOLED TEST QUERIES) ===")
    for k in ("lightgbm_lam0.0", "lightgbm_lam0.015", "ridge_lam0.0", "mlp_lam0.0", "lightgbm_text_only_lam0.0"):
        r = headline_models[k]
        print(
            f"  {k:28s} | nDCG@10={r['ndcg@10']:.4f} (Δ={r['delta_vs_best_single']:+.4f}, p={r['p_vs_best_single']:.4f}) "
            f"| Oracle={r['oracle_ndcg@10']:.4f} | Lat={r['mean_latency_ms']:.1f}ms (saves {r['latency_savings_vs_rerank_pct']:.1f}% vs rerank)"
        )


if __name__ == "__main__":
    main()
