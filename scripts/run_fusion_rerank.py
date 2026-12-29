"""Phase 4: Evaluate Hybrid Fusion (RRF, Min-Max, Z-Score), Cross-Encoder Reranking & RM3 Expansion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.data.loaders import load_dataset
from ragarena.evaluation import bootstrap_ci, compare_systems, evaluate_run, holm_bonferroni
from ragarena.fusion.fusion import NormMethod, reciprocal_rank_fusion, weighted_score_fusion
from ragarena.rerank.cross_encoder import CrossEncoderReranker
from ragarena.retrieval.bm25 import BM25Retriever
from ragarena.retrieval.query_transform import rm3_search_batch
from ragarena.utils.config import load_config, save_config
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.fusion_rerank")

DATASETS = ["scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper"]
RUNS_DIR = Path("data/processed/runs")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"


def _load_run(dataset: str, split: str, pipeline: str) -> dict[str, dict[str, float]]:
    path = RUNS_DIR / dataset / split / f"{pipeline}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _save_run(dataset: str, split: str, pipeline: str, run: dict[str, dict[str, float]]) -> None:
    path = RUNS_DIR / dataset / split / f"{pipeline}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run), encoding="utf-8")


def _tune_rrf_k(
    dev_qrels: dict[str, dict[str, int]],
    run_a: dict[str, dict[str, float]],
    run_b: dict[str, dict[str, float]],
    k_grid: list[int],
) -> tuple[int, float]:
    best_k, best_score = 60, -1.0
    for k in k_grid:
        fused, _ = reciprocal_rank_fusion([run_a, run_b], k=k, top_k=100)
        macro, _ = evaluate_run(dev_qrels, fused, ks=(10,))
        if macro["ndcg@10"] > best_score:
            best_score = macro["ndcg@10"]
            best_k = k
    return best_k, best_score


def _tune_weighted_alpha(
    dev_qrels: dict[str, dict[str, int]],
    run_a: dict[str, dict[str, float]],
    run_b: dict[str, dict[str, float]],
    norm: NormMethod,
    alpha_grid: list[float],
) -> tuple[float, float]:
    best_a, best_score = 0.5, -1.0
    for alpha in alpha_grid:
        fused, _ = weighted_score_fusion(run_a, run_b, alpha=alpha, norm=norm, top_k=100)
        macro, _ = evaluate_run(dev_qrels, fused, ks=(10,))
        if macro["ndcg@10"] > best_score:
            best_score = macro["ndcg@10"]
            best_a = alpha
    return best_a, best_score


def _record_row(
    dataset: str,
    pipeline: str,
    family: str,
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    latency_p50_ms: float,
    latency_p95_ms: float,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    macro, per_q = evaluate_run(qrels, run, ks=(1, 3, 5, 10, 20, 100))
    ndcg_ci = bootstrap_ci(list(per_q["ndcg@10"].values()), seed=42)
    rec10_ci = bootstrap_ci(list(per_q["recall@10"].values()), seed=42)
    mrr_ci = bootstrap_ci(list(per_q["mrr@10"].values()), seed=42)

    row: dict[str, Any] = {
        "dataset": dataset,
        "pipeline": pipeline,
        "family": family,
        "ndcg@10": round(macro["ndcg@10"], 5),
        "ndcg@10_ci_low": round(ndcg_ci.ci_low, 5),
        "ndcg@10_ci_high": round(ndcg_ci.ci_high, 5),
        "mrr@10": round(macro["mrr@10"], 5),
        "mrr@10_ci_low": round(mrr_ci.ci_low, 5),
        "mrr@10_ci_high": round(mrr_ci.ci_high, 5),
        "map@100": round(macro["map@100"], 5),
        "recall@1": round(macro["recall@1"], 5),
        "recall@5": round(macro["recall@5"], 5),
        "recall@10": round(macro["recall@10"], 5),
        "recall@10_ci_low": round(rec10_ci.ci_low, 5),
        "recall@10_ci_high": round(rec10_ci.ci_high, 5),
        "recall@20": round(macro["recall@20"], 5),
        "recall@100": round(macro["recall@100"], 5),
        "success@10": round(macro["success@10"], 5),
        "full_support_recall@10": round(macro["full_support_recall@10"], 5),
        "latency_p50_ms": round(latency_p50_ms, 3),
        "latency_p95_ms": round(latency_p95_ms, 3),
    }
    if extra:
        row.update(extra)
    return row, per_q["ndcg@10"]


def _plot_figures(df: pd.DataFrame, depth_records: list[dict[str, Any]]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Macro-average progression from single retriever -> fusion -> fusion+rerank
    macro = (
        df.groupby(["pipeline", "family"], as_index=False)
        .agg(ndcg10=("ndcg@10", "mean"), latency_p95_ms=("latency_p95_ms", "mean"))
        .sort_values("ndcg10", ascending=True)
    )
    palette = {"lexical": "#d97706", "hybrid": "#10b981", "reranked": "#8b5cf6"}
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    colors = [palette.get(str(f), "#64748b") for f in macro["family"]]
    ax.barh(macro["pipeline"], macro["ndcg10"], color=colors, alpha=0.85)
    for idx, (_, r) in enumerate(macro.iterrows()):
        ax.text(
            r["ndcg10"] + 0.005,
            idx,
            f"{r['ndcg10']:.4f} ({r['latency_p95_ms']:.0f}ms)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Macro-Averaged Test nDCG@10 (5 Datasets)")
    ax.set_title("Phase 4: Fusion, Query Expansion & Cross-Encoder Reranking")
    ax.set_xlim(0, min(1.0, float(macro["ndcg10"].max()) + 0.14))
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fusion_rerank_comparison.png")
    plt.close(fig)

    # 2. Rerank depth ablation (M = 20, 50, 100)
    if depth_records:
        ddf = pd.DataFrame(depth_records)
        d_macro = ddf.groupby("rerank_depth", as_index=False).agg(
            ndcg10=("ndcg@10", "mean"), latency_p95_ms=("latency_p95_ms", "mean")
        )
        fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
        ax1.plot(d_macro["rerank_depth"], d_macro["ndcg10"], marker="o", color="#8b5cf6", lw=2)
        ax1.set_xlabel("Rerank Depth M (candidates scored by cross-encoder)")
        ax1.set_ylabel("Macro Test nDCG@10", color="#8b5cf6")
        ax2 = ax1.twinx()
        ax2.plot(
            d_macro["rerank_depth"],
            d_macro["latency_p95_ms"],
            marker="s",
            linestyle="--",
            color="#ef4444",
            lw=2,
        )
        ax2.set_ylabel("Mean p95 Latency (ms)", color="#ef4444")
        ax1.set_title("Cross-Encoder Rerank Depth Trade-Off (Hybrid RRF BGE + MiniLM-L6)")
        ax1.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "rerank_depth_tradeoff.png")
        plt.close(fig)


def main() -> None:
    cfg = load_config("configs/fusion_rerank.yaml", base_path="configs/base.yaml")
    set_global_seed(int(cfg.get("seed", 42)))
    save_config(cfg, RESULTS_DIR / "fusion_rerank_config.yaml")

    base_df = pd.read_csv(RESULTS_DIR / "baselines.csv")
    lat_lookup = {
        (str(r["dataset"]), str(r["pipeline"])): (
            float(r["latency_p50_ms"]),
            float(r["latency_p95_ms"]),
        )
        for _, r in base_df.iterrows()
    }

    reranker = CrossEncoderReranker(
        model_name=str(cfg["reranker"]["model_name"]),
        max_length=int(cfg["reranker"]["max_length"]),
        max_doc_chars=int(cfg["reranker"]["max_doc_chars"]),
        batch_size=int(cfg["reranker"]["batch_size"]),
    )

    k_grid = [int(x) for x in cfg["rrf"]["k_grid"]]
    alpha_grid = [float(x) for x in cfg["weighted_fusion"]["alpha_grid"]]
    depth_grid = [int(x) for x in cfg["reranker"]["depth_grid"]]

    rows: list[dict[str, Any]] = []
    tuned_params: dict[str, Any] = {}
    depth_ablation: list[dict[str, Any]] = []
    sig_tests: list[dict[str, Any]] = []

    for ds in DATASETS:
        logger.info("=== Phase 4 Dataset: %s ===", ds)
        bundle = load_dataset(ds)
        corpus_map = {did: doc.full_text for did, doc in bundle.corpus.items()}
        dev_queries = {qid: q.text for qid, q in bundle.queries["dev"].items()}
        test_queries = {qid: q.text for qid, q in bundle.queries["test"].items()}
        dev_qrels = bundle.qrels["dev"]
        test_qrels = bundle.qrels["test"]

        bm25_dev = _load_run(ds, "dev", "bm25_default")
        bm25_test = _load_run(ds, "test", "bm25_default")
        bm25_p50, bm25_p95 = lat_lookup[(ds, "bm25_default")]

        bge_dev = _load_run(ds, "dev", "dense_bge_small")
        bge_test = _load_run(ds, "test", "dense_bge_small")
        bge_p50, bge_p95 = lat_lookup[(ds, "dense_bge_small")]
        _, bge_per_q = evaluate_run(test_qrels, bge_test, ks=(10,))

        ds_tuned: dict[str, Any] = {}

        # 1. Offline RM3 pseudo-relevance feedback query expansion on BM25
        bm25_idx = BM25Retriever(k1=1.5, b=0.75, idf_mode="lucene").fit(corpus_map)
        rm3_dev, _ = rm3_search_batch(dev_queries, bm25_idx, corpus_map, top_k=100)
        rm3_test, rm3_timing = rm3_search_batch(test_queries, bm25_idx, corpus_map, top_k=100)
        _save_run(ds, "dev", "bm25_rm3", rm3_dev)
        _save_run(ds, "test", "bm25_rm3", rm3_test)
        r_row, _ = _record_row(
            ds, "bm25_rm3", "lexical", test_qrels, rm3_test,
            rm3_timing.latency_p50_ms, rm3_timing.latency_p95_ms,
        )
        rows.append(r_row)
        logger.info("  bm25_rm3             | nDCG@10=%.4f | p95=%.1fms", r_row["ndcg@10"], r_row["latency_p95_ms"])

        # 2. RRF fusion for BM25 + each dense bi-encoder
        rrf_runs_dev: dict[str, dict[str, dict[str, float]]] = {}
        rrf_runs_test: dict[str, dict[str, dict[str, float]]] = {}
        for short_name, dense_key in [
            ("bge", "dense_bge_small"),
            ("gte", "dense_gte_small"),
            ("e5", "dense_e5_small"),
            ("minilm", "dense_minilm"),
        ]:
            d_dev = _load_run(ds, "dev", dense_key)
            d_test = _load_run(ds, "test", dense_key)
            d_p50, d_p95 = lat_lookup[(ds, dense_key)]

            best_k, best_dev = _tune_rrf_k(dev_qrels, bm25_dev, d_dev, k_grid)
            fused_dev, _ = reciprocal_rank_fusion([bm25_dev, d_dev], k=best_k, top_k=100)
            fused_test, f_ms = reciprocal_rank_fusion([bm25_test, d_test], k=best_k, top_k=100)

            pipe_name = f"hybrid_rrf_{short_name}"
            _save_run(ds, "dev", pipe_name, fused_dev)
            _save_run(ds, "test", pipe_name, fused_test)
            rrf_runs_dev[short_name] = fused_dev
            rrf_runs_test[short_name] = fused_test
            ds_tuned[pipe_name] = {"k": best_k, "dev_ndcg@10": round(best_dev, 5)}

            row, pq = _record_row(
                ds, pipe_name, "hybrid", test_qrels, fused_test,
                bm25_p50 + d_p50 + f_ms, bm25_p95 + d_p95 + f_ms,
                extra={"tuned_param": f"k={best_k}"},
            )
            rows.append(row)
            if short_name == "bge":
                cmp = compare_systems(bge_per_q["ndcg@10"], pq)
                sig_tests.append({"dataset": ds, "baseline": "dense_bge_small", "candidate": pipe_name, **cmp})
            logger.info("  %-20s | nDCG@10=%.4f | k=%d | p95=%.1fms", pipe_name, row["ndcg@10"], best_k, row["latency_p95_ms"])

        # 3. Weighted score fusion (min-max & z-score) for BM25 + BGE
        for norm in ("minmax", "zscore"):
            best_a, best_dev = _tune_weighted_alpha(dev_qrels, bm25_dev, bge_dev, norm, alpha_grid)
            f_dev, _ = weighted_score_fusion(bm25_dev, bge_dev, alpha=best_a, norm=norm, top_k=100)
            f_test, f_ms = weighted_score_fusion(bm25_test, bge_test, alpha=best_a, norm=norm, top_k=100)
            pipe_name = f"hybrid_{norm}_bge"
            _save_run(ds, "dev", pipe_name, f_dev)
            _save_run(ds, "test", pipe_name, f_test)
            ds_tuned[pipe_name] = {"alpha_bm25": best_a, "dev_ndcg@10": round(best_dev, 5)}

            row, pq = _record_row(
                ds, pipe_name, "hybrid", test_qrels, f_test,
                bm25_p50 + bge_p50 + f_ms, bm25_p95 + bge_p95 + f_ms,
                extra={"tuned_param": f"alpha={best_a:.1f}"},
            )
            rows.append(row)
            cmp = compare_systems(bge_per_q["ndcg@10"], pq)
            sig_tests.append({"dataset": ds, "baseline": "dense_bge_small", "candidate": pipe_name, **cmp})
            logger.info("  %-20s | nDCG@10=%.4f | alpha=%.1f | p95=%.1fms", pipe_name, row["ndcg@10"], best_a, row["latency_p95_ms"])

        # 4. Cross-encoder rerank depth ablation on Hybrid RRF BGE (tune depth on dev!)
        best_depth, best_depth_dev = 50, -1.0
        for depth in depth_grid:
            dev_rr, _ = reranker.rerank_run(
                dev_queries, corpus_map, rrf_runs_dev["bge"],
                rerank_depth=depth, top_k=100, measure_latency=False,
            )
            dev_macro, _ = evaluate_run(dev_qrels, dev_rr, ks=(10,))
            if dev_macro["ndcg@10"] > best_depth_dev:
                best_depth_dev = dev_macro["ndcg@10"]
                best_depth = depth

            test_rr, rr_timing = reranker.rerank_run(
                test_queries, corpus_map, rrf_runs_test["bge"],
                rerank_depth=depth, top_k=100, measure_latency=True,
            )
            test_macro, _ = evaluate_run(test_qrels, test_rr, ks=(10,))
            depth_ablation.append(
                {
                    "dataset": ds,
                    "rerank_depth": depth,
                    "dev_ndcg@10": round(dev_macro["ndcg@10"], 5),
                    "ndcg@10": round(test_macro["ndcg@10"], 5),
                    "recall@10": round(test_macro["recall@10"], 5),
                    "rerank_p50_ms": rr_timing.rerank_p50_ms,
                    "rerank_p95_ms": rr_timing.rerank_p95_ms,
                    "latency_p95_ms": round(bm25_p95 + bge_p95 + rr_timing.rerank_p95_ms, 3),
                }
            )
            if depth == 50:
                _save_run(ds, "dev", "hybrid_rrf_bge_rerank50", dev_rr)
                _save_run(ds, "test", "hybrid_rrf_bge_rerank50", test_rr)

        ds_tuned["rerank_depth_bge"] = {"best_depth": best_depth, "dev_ndcg@10": round(best_depth_dev, 5)}

        # 5. Reranked pipelines using dev-selected depth (and M=50 standard)
        rerank_targets = [
            ("bm25_rerank", bm25_dev, bm25_test, bm25_p50, bm25_p95, best_depth),
            ("dense_bge_rerank", bge_dev, bge_test, bge_p50, bge_p95, best_depth),
            ("hybrid_rrf_bge_rerank", rrf_runs_dev["bge"], rrf_runs_test["bge"], bm25_p50 + bge_p50, bm25_p95 + bge_p95, best_depth),
            ("hybrid_rrf_gte_rerank", rrf_runs_dev["gte"], rrf_runs_test["gte"], bm25_p50 + lat_lookup[(ds, "dense_gte_small")][0], bm25_p95 + lat_lookup[(ds, "dense_gte_small")][1], best_depth),
            ("hybrid_rrf_e5_rerank", rrf_runs_dev["e5"], rrf_runs_test["e5"], bm25_p50 + lat_lookup[(ds, "dense_e5_small")][0], bm25_p95 + lat_lookup[(ds, "dense_e5_small")][1], best_depth),
        ]
        for pipe_name, f_dev, f_test, base_p50, base_p95, depth in rerank_targets:
            rr_dev, _ = reranker.rerank_run(
                dev_queries, corpus_map, f_dev, rerank_depth=depth, top_k=100, measure_latency=False
            )
            rr_test, rr_timing = reranker.rerank_run(
                test_queries, corpus_map, f_test, rerank_depth=depth, top_k=100, measure_latency=True
            )
            _save_run(ds, "dev", pipe_name, rr_dev)
            _save_run(ds, "test", pipe_name, rr_test)
            row, pq = _record_row(
                ds, pipe_name, "reranked", test_qrels, rr_test,
                base_p50 + rr_timing.rerank_p50_ms,
                base_p95 + rr_timing.rerank_p95_ms,
                extra={"tuned_param": f"M={depth}", "rerank_p95_ms": rr_timing.rerank_p95_ms},
            )
            rows.append(row)
            cmp = compare_systems(bge_per_q["ndcg@10"], pq)
            sig_tests.append({"dataset": ds, "baseline": "dense_bge_small", "candidate": pipe_name, **cmp})
            logger.info(
                "  %-22s | nDCG@10=%.4f | M=%d | rerank_p95=%.1fms | total_p95=%.1fms",
                pipe_name, row["ndcg@10"], depth, rr_timing.rerank_p95_ms, row["latency_p95_ms"],
            )

        tuned_params[ds] = ds_tuned

    reranker.release_gpu()

    # Apply Holm-Bonferroni correction across significance tests
    p_boot = [float(s["p_bootstrap"]) for s in sig_tests]
    p_wilc = [float(s["p_wilcoxon"]) for s in sig_tests]
    for s, adj_b, adj_w in zip(sig_tests, holm_bonferroni(p_boot), holm_bonferroni(p_wilc), strict=True):
        s["p_bootstrap_holm"] = round(adj_b, 6)
        s["p_wilcoxon_holm"] = round(adj_w, 6)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fusion_rerank.csv", index=False)

    macro_summary = (
        df.groupby(["pipeline", "family"], as_index=False)[
            ["ndcg@10", "mrr@10", "map@100", "recall@10", "recall@100", "full_support_recall@10", "latency_p50_ms", "latency_p95_ms"]
        ]
        .mean()
        .sort_values("ndcg@10", ascending=False)
    )
    (RESULTS_DIR / "fusion_rerank_detailed.json").write_text(
        json.dumps(
            {
                "per_dataset": rows,
                "macro_average": macro_summary.to_dict(orient="records"),
                "dev_tuned_params": tuned_params,
                "significance_tests_vs_bge": sig_tests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS_DIR / "rerank_depth_ablation.json").write_text(
        json.dumps(depth_ablation, indent=2), encoding="utf-8"
    )

    _plot_figures(df, depth_ablation)
    with mlflow_run("ragarena", "phase4_fusion_rerank", params={"datasets": len(DATASETS)}) as mlf:
        if mlf is not None:
            for rec in macro_summary.to_dict(orient="records"):
                mlf.log_metric(f"macro_ndcg10_{rec['pipeline']}", float(rec["ndcg@10"]))

    print("\n=== PHASE 4 MACRO-AVERAGE FUSION & RERANKING (5 DATASETS) ===")
    print(macro_summary.to_string(index=False))


if __name__ == "__main__":
    main()
