"""Phase 3: Run all retrieval baselines across all 5 benchmarks + FAISS HNSW ablation.

Pipelines evaluated:
  1. bm25_default     (own BM25, Lucene IDF, k1=1.5, b=0.75)
  2. bm25_tuned       (own BM25, (k1, b) tuned on dev split per dataset)
  3. tfidf            (sublinear TF-IDF cosine)
  4. dense_minilm     (sentence-transformers/all-MiniLM-L6-v2)
  5. dense_bge_small  (BAAI/bge-small-en-v1.5)
  6. dense_e5_small   (intfloat/e5-small-v2)
  7. dense_gte_small  (thenlper/gte-small)

All per-query runs (dev and test, top-100) are cached under data/processed/runs/
for direct reuse by Phases 4, 8, 9, 10, and 11.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.data.loaders import load_dataset
from ragarena.evaluation import bootstrap_ci, evaluate_run
from ragarena.retrieval.bm25 import BM25Retriever, RetrievalTiming
from ragarena.retrieval.dense import DEFAULT_DENSE_MODELS, DenseRetriever
from ragarena.retrieval.tfidf import TfidfRetriever
from ragarena.utils.config import load_config, save_config
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.baselines")

DATASETS = ["scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper"]
RUNS_DIR = Path("data/processed/runs")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

PIPELINE_FAMILY = {
    "bm25_default": "lexical",
    "bm25_tuned": "lexical",
    "tfidf": "lexical",
    "dense_minilm": "dense",
    "dense_bge_small": "dense",
    "dense_e5_small": "dense",
    "dense_gte_small": "dense",
}


def _save_run(dataset: str, split: str, pipeline: str, run: dict[str, dict[str, float]]) -> Path:
    path = RUNS_DIR / dataset / split / f"{pipeline}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def _load_run_if_exists(
    dataset: str, split: str, pipeline: str
) -> dict[str, dict[str, float]] | None:
    path = RUNS_DIR / dataset / split / f"{pipeline}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _summarize_metrics(
    dataset: str,
    pipeline: str,
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    timing: RetrievalTiming,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    macro, per_q = evaluate_run(qrels, run, ks=(1, 3, 5, 10, 20, 100))
    ndcg_ci = bootstrap_ci(list(per_q["ndcg@10"].values()), seed=42)
    rec10_ci = bootstrap_ci(list(per_q["recall@10"].values()), seed=42)
    mrr_ci = bootstrap_ci(list(per_q["mrr@10"].values()), seed=42)

    row: dict[str, Any] = {
        "dataset": dataset,
        "pipeline": pipeline,
        "family": PIPELINE_FAMILY[pipeline],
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
        "latency_p50_ms": timing.latency_p50_ms,
        "latency_p95_ms": timing.latency_p95_ms,
        "index_build_s": timing.index_build_s,
        "index_size_mb": timing.index_size_mb,
    }
    if extra:
        row.update(extra)
    return row


def tune_bm25_on_dev(
    bm25: BM25Retriever,
    dev_queries: dict[str, str],
    dev_qrels: dict[str, dict[str, int]],
) -> tuple[float, float, float]:
    """Grid search (k1, b) strictly on the dev split."""
    best_score = -1.0
    best_params = (1.5, 0.75)
    for k1 in (0.6, 0.9, 1.2, 1.5, 2.0):
        for b in (0.3, 0.5, 0.65, 0.75, 0.9):
            bm25.set_params(k1=k1, b=b)
            run, _ = bm25.search_batch(dev_queries, top_k=20)
            macro, _ = evaluate_run(dev_qrels, run, ks=(10,))
            score = macro["ndcg@10"]
            if score > best_score:
                best_score = score
                best_params = (k1, b)
    return best_params[0], best_params[1], best_score


def _save_query_embs(dataset: str, split: str, model_key: str, qids: list[str], q_embs: Any) -> None:
    import numpy as np

    folder = Path("data/processed/embeddings") / dataset
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{model_key}_{split}_queries.npy", q_embs)
    (folder / f"{model_key}_{split}_qids.json").write_text(json.dumps(qids), encoding="utf-8")


def plot_baseline_figures(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Grouped bar chart of nDCG@10 across datasets
    pivot = df.pivot(index="dataset", columns="pipeline", values="ndcg@10").loc[DATASETS]
    order = [
        "tfidf",
        "bm25_default",
        "bm25_tuned",
        "dense_minilm",
        "dense_gte_small",
        "dense_e5_small",
        "dense_bge_small",
    ]
    order = [c for c in order if c in pivot.columns]
    pivot = pivot[order]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    pivot.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("Test nDCG@10")
    ax.set_xlabel("")
    ax.set_title("Phase 3 Retrieval Baselines: Test nDCG@10 Across All 5 Benchmarks")
    ax.set_ylim(0, min(1.0, float(pivot.max().max()) + 0.12))
    ax.legend(title="Retriever", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baselines_ndcg10.png")
    plt.close(fig)

    # 2. Macro-average quality vs p95 latency
    macro_df = (
        df.groupby(["pipeline", "family"], as_index=False)
        .agg(ndcg10=("ndcg@10", "mean"), latency_p95_ms=("latency_p95_ms", "mean"))
        .sort_values("ndcg10", ascending=False)
    )
    colors = {"lexical": "#d97706", "dense": "#2563eb"}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for _, row in macro_df.iterrows():
        c = colors.get(str(row["family"]), "#64748b")
        ax.scatter(row["latency_p95_ms"], row["ndcg10"], s=110, color=c, alpha=0.9)
        ax.annotate(
            str(row["pipeline"]),
            (row["latency_p95_ms"], row["ndcg10"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax.set_xlabel("Mean p95 Query Latency (ms)")
    ax.set_ylabel("Macro-Averaged Test nDCG@10 (5 Datasets)")
    ax.set_title("Baselines Quality vs. Latency Trade-Off")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baselines_latency_vs_quality.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/baselines.yaml", base_path="configs/base.yaml")
    set_global_seed(int(cfg.get("seed", 42)))
    save_config(cfg, RESULTS_DIR / "baselines_config.yaml")
    rows: list[dict[str, Any]] = []
    tuned_bm25_params: dict[str, dict[str, float]] = {}

    for ds in DATASETS:
        logger.info("=== Dataset: %s ===", ds)
        bundle = load_dataset(ds)
        corpus_map = {did: doc.full_text for did, doc in bundle.corpus.items()}
        dev_queries = {qid: q.text for qid, q in bundle.queries["dev"].items()}
        test_queries = {qid: q.text for qid, q in bundle.queries["test"].items()}
        dev_qrels = bundle.qrels["dev"]
        test_qrels = bundle.qrels["test"]

        # 1. BM25 default
        bm25 = BM25Retriever(k1=1.5, b=0.75, idf_mode="lucene").fit(corpus_map)
        dev_run, _ = bm25.search_batch(dev_queries, top_k=100)
        test_run, test_timing = bm25.search_batch(test_queries, top_k=100)
        _save_run(ds, "dev", "bm25_default", dev_run)
        _save_run(ds, "test", "bm25_default", test_run)
        row = _summarize_metrics(ds, "bm25_default", test_qrels, test_run, test_timing)
        rows.append(row)
        logger.info(
            "  bm25_default   | nDCG@10=%.4f | R@10=%.4f | p95=%.1fms",
            row["ndcg@10"],
            row["recall@10"],
            row["latency_p95_ms"],
        )

        # 2. BM25 dev-tuned
        best_k1, best_b, best_dev = tune_bm25_on_dev(bm25, dev_queries, dev_qrels)
        tuned_bm25_params[ds] = {"k1": best_k1, "b": best_b, "dev_ndcg@10": round(best_dev, 5)}
        bm25.set_params(k1=best_k1, b=best_b)
        dev_run_t, _ = bm25.search_batch(dev_queries, top_k=100)
        test_run_t, test_timing_t = bm25.search_batch(test_queries, top_k=100)
        _save_run(ds, "dev", "bm25_tuned", dev_run_t)
        _save_run(ds, "test", "bm25_tuned", test_run_t)
        row = _summarize_metrics(
            ds,
            "bm25_tuned",
            test_qrels,
            test_run_t,
            test_timing_t,
            extra={"tuned_k1": best_k1, "tuned_b": best_b},
        )
        rows.append(row)
        logger.info(
            "  bm25_tuned     | nDCG@10=%.4f | R@10=%.4f | (k1=%.1f, b=%.2f)",
            row["ndcg@10"],
            row["recall@10"],
            best_k1,
            best_b,
        )

        # 3. TF-IDF
        tfidf = TfidfRetriever().fit(corpus_map)
        dev_run_tf, _ = tfidf.search_batch(dev_queries, top_k=100)
        test_run_tf, test_timing_tf = tfidf.search_batch(test_queries, top_k=100)
        _save_run(ds, "dev", "tfidf", dev_run_tf)
        _save_run(ds, "test", "tfidf", test_run_tf)
        row = _summarize_metrics(ds, "tfidf", test_qrels, test_run_tf, test_timing_tf)
        rows.append(row)
        logger.info(
            "  tfidf          | nDCG@10=%.4f | R@10=%.4f | p95=%.1fms",
            row["ndcg@10"],
            row["recall@10"],
            row["latency_p95_ms"],
        )

        # 4-7. Dense Bi-Encoders
        for model_key, spec in DEFAULT_DENSE_MODELS.items():
            retriever = DenseRetriever(spec, batch_size=128).fit(corpus_map, cache_tag=ds)
            dev_run_d, _ = retriever.search_batch(
                dev_queries, top_k=100, measure_single_query_latency=False
            )
            test_run_d, test_timing_d = retriever.search_batch(
                test_queries, top_k=100, measure_single_query_latency=True
            )
            _save_run(ds, "dev", model_key, dev_run_d)
            _save_run(ds, "test", model_key, test_run_d)
            row = _summarize_metrics(ds, model_key, test_qrels, test_run_d, test_timing_d)
            rows.append(row)
            logger.info(
                "  %-14s | nDCG@10=%.4f | R@10=%.4f | p95=%.1fms | build=%.1fs",
                model_key,
                row["ndcg@10"],
                row["recall@10"],
                row["latency_p95_ms"],
                row["index_build_s"],
            )

            # Save query embeddings for bge-small (reused by FAISS ablation & Phase 9 Router!)
            if model_key == "dense_bge_small":
                dev_qids = list(dev_queries.keys())
                test_qids = list(test_queries.keys())
                _save_query_embs(
                    ds, "dev", model_key, dev_qids,
                    retriever.encode_texts([dev_queries[q] for q in dev_qids], is_query=True),
                )
                _save_query_embs(
                    ds, "test", model_key, test_qids,
                    retriever.encode_texts([test_queries[q] for q in test_qids], is_query=True),
                )
            retriever.release_gpu()

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "baselines.csv", index=False)

    # Compute macro average across all 5 datasets
    macro_summary = (
        df.groupby(["pipeline", "family"], as_index=False)[
            [
                "ndcg@10",
                "mrr@10",
                "map@100",
                "recall@10",
                "recall@100",
                "full_support_recall@10",
                "latency_p50_ms",
                "latency_p95_ms",
            ]
        ]
        .mean()
        .sort_values("ndcg@10", ascending=False)
    )
    (RESULTS_DIR / "baselines_detailed.json").write_text(
        json.dumps(
            {
                "per_dataset": rows,
                "macro_average": macro_summary.to_dict(orient="records"),
                "bm25_dev_tuned_params": tuned_bm25_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_baseline_figures(df)
    with mlflow_run("ragarena", "phase3_baselines", params={"datasets": len(DATASETS)}) as mlf:
        if mlf is not None:
            for rec in macro_summary.to_dict(orient="records"):
                mlf.log_metric(f"macro_ndcg10_{rec['pipeline']}", float(rec["ndcg@10"]))
    print("\n=== PHASE 3 MACRO-AVERAGE BASELINES (5 DATASETS) ===")
    print(macro_summary.to_string(index=False))


if __name__ == "__main__":
    main()
