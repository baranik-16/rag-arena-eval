"""Phase 5: Chunking Study on Qasper full-text papers + FiQA long-document slice.

Evaluates 10 chunking strategies x 3 retrievers (BM25, dense_bge_small, Hybrid RRF) on Qasper,
measuring document-level nDCG@10 & Recall@10 (max_score aggregation), chunk-level gold evidence
span recall@5/@10, evidence-split rate, chunk count, index size (MB), and query latency.
Also exports real Qasper CC-BY-4.0 paper previews for the Chunking Lab UI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.chunking.chunkers import (
    Chunk,
    _sentence_spans,
    aggregate_chunk_run_to_docs,
    chunk_fixed_tokens,
    chunk_parent_child,
    chunk_recursive_structure,
    chunk_semantic_from_embeddings,
    chunk_sentence_based,
    compute_evidence_split_rate,
    evaluate_chunk_evidence_recall,
)
from ragarena.data.loaders import Document, load_dataset
from ragarena.evaluation import bootstrap_ci, evaluate_run
from ragarena.fusion.fusion import reciprocal_rank_fusion
from ragarena.retrieval.bm25 import BM25Retriever
from ragarena.retrieval.dense import DEFAULT_DENSE_MODELS, DenseRetriever
from ragarena.utils.config import load_config, save_config
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.chunking_study")

OUT_DIR = Path("results/chunking")
FIGURES_DIR = Path("results/figures")


def _build_chunks_for_strategy(
    strategy: str,
    corpus: dict[str, Document],
    semantic_cache: dict[str, tuple[list[tuple[int, int, int]], np.ndarray]] | None = None,
) -> dict[str, list[Chunk]]:
    chunks_by_doc: dict[str, list[Chunk]] = {}
    for doc_id, doc in corpus.items():
        text = doc.text
        if strategy == "fixed_128_o0":
            chs = chunk_fixed_tokens(doc_id, text, chunk_size=128, overlap_ratio=0.0)
        elif strategy == "fixed_128_o20":
            chs = chunk_fixed_tokens(doc_id, text, chunk_size=128, overlap_ratio=0.2)
        elif strategy == "fixed_256_o0":
            chs = chunk_fixed_tokens(doc_id, text, chunk_size=256, overlap_ratio=0.0)
        elif strategy == "fixed_256_o20":
            chs = chunk_fixed_tokens(doc_id, text, chunk_size=256, overlap_ratio=0.2)
        elif strategy == "fixed_512_o0":
            chs = chunk_fixed_tokens(doc_id, text, chunk_size=512, overlap_ratio=0.0)
        elif strategy == "fixed_512_o20":
            chs = chunk_fixed_tokens(doc_id, text, chunk_size=512, overlap_ratio=0.2)
        elif strategy == "sentence_256":
            chs = chunk_sentence_based(doc_id, text, target_tokens=256, sentence_overlap=1)
        elif strategy == "recursive_256":
            chs = chunk_recursive_structure(doc_id, text, target_tokens=256)
        elif strategy == "parent_child_128_512":
            chs = chunk_parent_child(doc_id, text, child_size=128, parent_size=512)
        elif strategy == "semantic_bge":
            assert semantic_cache is not None
            spans, embs = semantic_cache[doc_id]
            chs = chunk_semantic_from_embeddings(doc_id, text, spans, embs)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
        chunks_by_doc[doc_id] = chs
    return chunks_by_doc


def _precompute_sentence_embeddings(
    corpus: dict[str, Document],
) -> dict[str, tuple[list[tuple[int, int, int]], np.ndarray]]:
    """Fast GPU sentence embeddings with all-MiniLM-L6-v2 for semantic chunking breakpoints."""
    logger.info("Encoding sentence embeddings across %d documents for semantic chunking...", len(corpus))
    mini = DenseRetriever(DEFAULT_DENSE_MODELS["dense_minilm"], batch_size=512)
    doc_spans: dict[str, list[tuple[int, int, int]]] = {}
    all_sents: list[str] = []
    counts: list[tuple[str, int]] = []

    for doc_id, doc in corpus.items():
        spans = _sentence_spans(doc.text)
        doc_spans[doc_id] = spans
        for s, e, _ in spans:
            all_sents.append(doc.text[s:e][:400])
        counts.append((doc_id, len(spans)))

    all_embs = mini.encode_texts(all_sents, is_query=False)
    mini.release_gpu()

    cache: dict[str, tuple[list[tuple[int, int, int]], np.ndarray]] = {}
    offset = 0
    for doc_id, cnt in counts:
        cache[doc_id] = (doc_spans[doc_id], all_embs[offset : offset + cnt])
        offset += cnt
    return cache


def _export_chunking_previews(
    bundle_corpus: dict[str, Document],
    test_queries: dict[str, Any],
    all_strategy_chunks: dict[str, dict[str, list[Chunk]]],
    max_papers: int = 12,
) -> list[dict[str, Any]]:
    """Export real CC-BY-4.0 Qasper paper slices with gold evidence spans and chunk boundaries."""
    # Pick test papers that have rich matched evidence spans within first 12,000 chars
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for q in test_queries.values():
        for sp in q.evidence_spans:
            if int(sp["end_char"]) <= 12000:
                by_doc.setdefault(str(sp["doc_id"]), []).append(
                    {
                        "query_id": q.query_id,
                        "question": q.text,
                        "start_char": int(sp["start_char"]),
                        "end_char": int(sp["end_char"]),
                        "text": str(sp["text"])[:400],
                    }
                )

    chosen_docs = sorted(by_doc.keys(), key=lambda d: -len(by_doc[d]))[:max_papers]
    previews: list[dict[str, Any]] = []
    for doc_id in chosen_docs:
        doc = bundle_corpus[doc_id]
        excerpt = doc.text[:12000]
        spans = by_doc[doc_id][:6]
        strat_bounds: dict[str, list[dict[str, Any]]] = {}
        for strat, ch_map in all_strategy_chunks.items():
            chs = [c for c in ch_map[doc_id] if c.start_char < len(excerpt)]
            strat_bounds[strat] = [
                {
                    "chunk_id": c.chunk_id,
                    "start_char": c.start_char,
                    "end_char": min(c.end_char, len(excerpt)),
                    "n_tokens": c.n_tokens,
                }
                for c in chs
            ]
        previews.append(
            {
                "dataset": "qasper",
                "doc_id": doc_id,
                "title": doc.title,
                "licence": "CC BY 4.0 (Dasigi et al., 2021)",
                "text": excerpt,
                "total_doc_chars": len(doc.text),
                "evidence_spans": spans,
                "strategies": strat_bounds,
            }
        )
    return previews


def _plot_chunking_figures(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    qdf = df[df["dataset"] == "qasper"].copy()

    # 1. Quality (nDCG@10) across chunking strategies for BM25, BGE, Hybrid
    pivot = qdf.pivot(index="strategy", columns="retriever", values="ndcg@10")
    strat_order = [
        "fixed_128_o0",
        "fixed_128_o20",
        "fixed_256_o0",
        "fixed_256_o20",
        "fixed_512_o0",
        "fixed_512_o20",
        "sentence_256",
        "recursive_256",
        "semantic_bge",
        "parent_child_128_512",
    ]
    strat_order = [s for s in strat_order if s in pivot.index]
    pivot = pivot.loc[strat_order]

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    pivot.plot(kind="bar", ax=ax, width=0.78, color=["#d97706", "#2563eb", "#10b981"])
    ax.axhline(0.1751, color="#2563eb", linestyle=":", linewidth=1.3, label="Unchunked BGE (512t trunc)")
    ax.axhline(0.2873, color="#d97706", linestyle="--", linewidth=1.3, label="Unchunked BM25")
    ax.set_ylabel("Qasper Test nDCG@10 (Doc-Level max_score)")
    ax.set_xlabel("")
    ax.set_title("Phase 5 Chunking Study on Qasper Full-Text Papers (3,723 Tokens Avg)")
    plt.xticks(rotation=25, ha="right")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "chunking_ndcg10.png")
    fig.savefig(FIGURES_DIR / "chunking_ndcg10.png")
    plt.close(fig)

    # 2. Evidence-split rate vs Span Recall@10 (Hybrid)
    hyb = qdf[qdf["retriever"] == "hybrid_rrf_bge"].set_index("strategy").loc[strat_order]
    fig, ax1 = plt.subplots(figsize=(10.5, 4.5))
    x = np.arange(len(strat_order))
    ax1.bar(x - 0.18, hyb["evidence_split_rate"] * 100.0, width=0.35, color="#ef4444", alpha=0.8, label="Evidence-Split Rate (%)")
    ax1.set_ylabel("Evidence-Split Rate (%)", color="#ef4444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(strat_order, rotation=25, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x + 0.18, hyb["span_recall@10"] * 100.0, color="#10b981", marker="o", lw=2, label="Chunk Span Recall@10 (%)")
    ax2.set_ylabel("Chunk Gold-Span Recall@10 (%)", color="#10b981")
    ax1.set_title("Evidence-Split Rate vs. Gold-Span Retrieval Recall (Qasper Hybrid RRF)")
    ax1.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "chunking_split_rate.png")
    fig.savefig(FIGURES_DIR / "chunking_split_rate.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/chunking.yaml", base_path="configs/base.yaml")
    set_global_seed(int(cfg.get("seed", 42)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_config(cfg, OUT_DIR / "chunking_config.yaml")

    strategies: list[str] = list(cfg["strategies"])
    bge_spec = DEFAULT_DENSE_MODELS["dense_bge_small"]

    # === 1. Primary Study: Qasper Full-Text NLP Papers ===
    qasper = load_dataset("qasper")
    test_queries = {qid: q.text for qid, q in qasper.queries["test"].items()}
    test_qrels = qasper.qrels["test"]
    query_ev = {qid: q.evidence_spans for qid, q in qasper.queries["test"].items()}
    all_test_spans = [sp for spans in query_ev.values() for sp in spans]

    sem_cache = _precompute_sentence_embeddings(qasper.corpus)
    all_strategy_chunks: dict[str, dict[str, list[Chunk]]] = {}

    rows: list[dict[str, Any]] = []
    bge = DenseRetriever(bge_spec, batch_size=int(cfg.get("batch_size", 256)))

    for strat in strategies:
        logger.info("=== Qasper Chunking Strategy: %s ===", strat)
        chunks_by_doc = _build_chunks_for_strategy(strat, qasper.corpus, semantic_cache=sem_cache)
        all_strategy_chunks[strat] = chunks_by_doc

        flat_chunks = [c for chs in chunks_by_doc.values() for c in chs]
        chunk_corpus = {c.chunk_id: f"{qasper.corpus[c.doc_id].title}\n{c.text}" for c in flat_chunks}
        chunk_to_doc = {c.chunk_id: c.doc_id for c in flat_chunks}
        chunk_lookup = {c.chunk_id: c for c in flat_chunks}
        n_chunks = len(flat_chunks)
        avg_chunk_tok = round(float(np.mean([c.n_tokens for c in flat_chunks])), 1)

        split_stats = compute_evidence_split_rate(
            chunks_by_doc, all_test_spans, use_parent_bounds=(strat == "parent_child_128_512")
        )

        # A. BM25 over chunks
        bm25 = BM25Retriever(k1=1.5, b=0.75, idf_mode="lucene").fit(chunk_corpus)
        bm25_c_run, bm25_t = bm25.search_batch(test_queries, top_k=200)
        bm25_doc_run = aggregate_chunk_run_to_docs(bm25_c_run, chunk_to_doc, top_k=100)
        bm25_macro, bm25_pq = evaluate_run(test_qrels, bm25_doc_run, ks=(5, 10, 20, 100))
        bm25_ci = bootstrap_ci(list(bm25_pq["ndcg@10"].values()), seed=42)
        bm25_span = evaluate_chunk_evidence_recall(bm25_c_run, chunk_lookup, query_ev, ks=(5, 10))

        rows.append(
            {
                "dataset": "qasper",
                "strategy": strat,
                "retriever": "bm25",
                "n_chunks": n_chunks,
                "avg_chunk_tokens": avg_chunk_tok,
                "evidence_split_rate": split_stats["evidence_split_rate"],
                "ndcg@10": round(bm25_macro["ndcg@10"], 5),
                "ndcg@10_ci_low": round(bm25_ci.ci_low, 5),
                "ndcg@10_ci_high": round(bm25_ci.ci_high, 5),
                "recall@10": round(bm25_macro["recall@10"], 5),
                "recall@100": round(bm25_macro["recall@100"], 5),
                "span_recall@5": bm25_span["span_recall@5"],
                "span_recall@10": bm25_span["span_recall@10"],
                "index_size_mb": bm25_t.index_size_mb,
                "index_build_s": bm25_t.index_build_s,
                "latency_p50_ms": bm25_t.latency_p50_ms,
                "latency_p95_ms": bm25_t.latency_p95_ms,
            }
        )

        # B. Dense BGE-small over chunks
        bge.fit(chunk_corpus, cache_tag=f"qasper_chunk_{strat}")
        bge_c_run, bge_t = bge.search_batch(test_queries, top_k=200, measure_single_query_latency=True)
        bge_doc_run = aggregate_chunk_run_to_docs(bge_c_run, chunk_to_doc, top_k=100)
        bge_macro, bge_pq = evaluate_run(test_qrels, bge_doc_run, ks=(5, 10, 20, 100))
        bge_ci = bootstrap_ci(list(bge_pq["ndcg@10"].values()), seed=42)
        bge_span = evaluate_chunk_evidence_recall(bge_c_run, chunk_lookup, query_ev, ks=(5, 10))

        rows.append(
            {
                "dataset": "qasper",
                "strategy": strat,
                "retriever": "dense_bge_small",
                "n_chunks": n_chunks,
                "avg_chunk_tokens": avg_chunk_tok,
                "evidence_split_rate": split_stats["evidence_split_rate"],
                "ndcg@10": round(bge_macro["ndcg@10"], 5),
                "ndcg@10_ci_low": round(bge_ci.ci_low, 5),
                "ndcg@10_ci_high": round(bge_ci.ci_high, 5),
                "recall@10": round(bge_macro["recall@10"], 5),
                "recall@100": round(bge_macro["recall@100"], 5),
                "span_recall@5": bge_span["span_recall@5"],
                "span_recall@10": bge_span["span_recall@10"],
                "index_size_mb": bge_t.index_size_mb,
                "index_build_s": bge_t.index_build_s,
                "latency_p50_ms": bge_t.latency_p50_ms,
                "latency_p95_ms": bge_t.latency_p95_ms,
            }
        )

        # C. Hybrid RRF (BM25 + BGE at chunk level -> aggregate to doc level)
        hyb_c_run, f_ms = reciprocal_rank_fusion([bm25_c_run, bge_c_run], k=60, top_k=200)
        hyb_doc_run = aggregate_chunk_run_to_docs(hyb_c_run, chunk_to_doc, top_k=100)
        hyb_macro, hyb_pq = evaluate_run(test_qrels, hyb_doc_run, ks=(5, 10, 20, 100))
        hyb_ci = bootstrap_ci(list(hyb_pq["ndcg@10"].values()), seed=42)
        hyb_span = evaluate_chunk_evidence_recall(hyb_c_run, chunk_lookup, query_ev, ks=(5, 10))

        rows.append(
            {
                "dataset": "qasper",
                "strategy": strat,
                "retriever": "hybrid_rrf_bge",
                "n_chunks": n_chunks,
                "avg_chunk_tokens": avg_chunk_tok,
                "evidence_split_rate": split_stats["evidence_split_rate"],
                "ndcg@10": round(hyb_macro["ndcg@10"], 5),
                "ndcg@10_ci_low": round(hyb_ci.ci_low, 5),
                "ndcg@10_ci_high": round(hyb_ci.ci_high, 5),
                "recall@10": round(hyb_macro["recall@10"], 5),
                "recall@100": round(hyb_macro["recall@100"], 5),
                "span_recall@5": hyb_span["span_recall@5"],
                "span_recall@10": hyb_span["span_recall@10"],
                "index_size_mb": round(bm25_t.index_size_mb + bge_t.index_size_mb, 3),
                "index_build_s": round(bm25_t.index_build_s + bge_t.index_build_s, 3),
                "latency_p50_ms": round(bm25_t.latency_p50_ms + bge_t.latency_p50_ms + f_ms, 3),
                "latency_p95_ms": round(bm25_t.latency_p95_ms + bge_t.latency_p95_ms + f_ms, 3),
            }
        )

        # Save best chunked Qasper runs (fixed_256_o20 & recursive_256) for downstream Phase 7/8
        if strat in ("fixed_256_o20", "recursive_256"):
            rdir = Path("data/processed/runs/qasper/test")
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / f"chunked_{strat}_bge.json").write_text(json.dumps(bge_doc_run), encoding="utf-8")
            (rdir / f"chunked_{strat}_hybrid.json").write_text(json.dumps(hyb_doc_run), encoding="utf-8")

        logger.info(
            "  %-20s | chunks=%5d | split=%.1f%% | BM25=%.4f | BGE=%.4f | Hybrid=%.4f | SpanR@10=%.4f",
            strat,
            n_chunks,
            split_stats["evidence_split_rate"] * 100.0,
            bm25_macro["ndcg@10"],
            bge_macro["ndcg@10"],
            hyb_macro["ndcg@10"],
            hyb_span["span_recall@10"],
        )

    # === 2. Secondary Validation: FiQA Long-Document Slice (>= 300 tokens) ===
    logger.info("=== FiQA Long-Document Slice (>= 300 tokens) ===")
    fiqa = load_dataset("fiqa")
    long_doc_ids = {did for did, d in fiqa.corpus.items() if len(d.full_text.split()) >= 300}
    long_test_qrels = {
        qid: {did: sc for did, sc in rels.items() if did in long_doc_ids}
        for qid, rels in fiqa.qrels["test"].items()
    }
    long_test_qrels = {qid: rels for qid, rels in long_test_qrels.items() if rels}
    long_test_queries = {qid: fiqa.queries["test"][qid].text for qid in long_test_qrels}
    long_corpus = {did: fiqa.corpus[did] for did in long_doc_ids}
    logger.info("FiQA long-doc slice: %d docs, %d test queries", len(long_corpus), len(long_test_queries))

    for strat in ("fixed_128_o20", "fixed_256_o20", "fixed_512_o20", "recursive_256"):
        ch_map = _build_chunks_for_strategy(strat, long_corpus)
        flat = [c for chs in ch_map.values() for c in chs]
        c_corpus = {c.chunk_id: c.text for c in flat}
        c_to_d = {c.chunk_id: c.doc_id for c in flat}

        bm25 = BM25Retriever(k1=1.5, b=0.75, idf_mode="lucene").fit(c_corpus)
        b_c_run, b_t = bm25.search_batch(long_test_queries, top_k=200)
        b_doc_run = aggregate_chunk_run_to_docs(b_c_run, c_to_d, top_k=100)
        bm, bpq = evaluate_run(long_test_qrels, b_doc_run, ks=(10, 100))
        bci = bootstrap_ci(list(bpq["ndcg@10"].values()), seed=42)
        rows.append(
            {
                "dataset": "fiqa_long_slice",
                "strategy": strat,
                "retriever": "bm25",
                "n_chunks": len(flat),
                "avg_chunk_tokens": round(float(np.mean([c.n_tokens for c in flat])), 1),
                "evidence_split_rate": None,
                "ndcg@10": round(bm["ndcg@10"], 5),
                "ndcg@10_ci_low": round(bci.ci_low, 5),
                "ndcg@10_ci_high": round(bci.ci_high, 5),
                "recall@10": round(bm["recall@10"], 5),
                "recall@100": round(bm["recall@100"], 5),
                "span_recall@5": None,
                "span_recall@10": None,
                "index_size_mb": b_t.index_size_mb,
                "index_build_s": b_t.index_build_s,
                "latency_p50_ms": b_t.latency_p50_ms,
                "latency_p95_ms": b_t.latency_p95_ms,
            }
        )

        bge.fit(c_corpus, cache_tag=f"fiqa_long_chunk_{strat}")
        d_c_run, d_t = bge.search_batch(long_test_queries, top_k=200, measure_single_query_latency=True)
        d_doc_run = aggregate_chunk_run_to_docs(d_c_run, c_to_d, top_k=100)
        dm, dpq = evaluate_run(long_test_qrels, d_doc_run, ks=(10, 100))
        dci = bootstrap_ci(list(dpq["ndcg@10"].values()), seed=42)
        rows.append(
            {
                "dataset": "fiqa_long_slice",
                "strategy": strat,
                "retriever": "dense_bge_small",
                "n_chunks": len(flat),
                "avg_chunk_tokens": round(float(np.mean([c.n_tokens for c in flat])), 1),
                "evidence_split_rate": None,
                "ndcg@10": round(dm["ndcg@10"], 5),
                "ndcg@10_ci_low": round(dci.ci_low, 5),
                "ndcg@10_ci_high": round(dci.ci_high, 5),
                "recall@10": round(dm["recall@10"], 5),
                "recall@100": round(dm["recall@100"], 5),
                "span_recall@5": None,
                "span_recall@10": None,
                "index_size_mb": d_t.index_size_mb,
                "index_build_s": d_t.index_build_s,
                "latency_p50_ms": d_t.latency_p50_ms,
                "latency_p95_ms": d_t.latency_p95_ms,
            }
        )
        logger.info("  fiqa_long %-14s | BM25=%.4f | BGE=%.4f", strat, bm["ndcg@10"], dm["ndcg@10"])

    bge.release_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "chunking_results.csv", index=False)

    previews = _export_chunking_previews(qasper.corpus, qasper.queries["test"], all_strategy_chunks)
    (OUT_DIR / "chunk_previews.json").write_text(json.dumps(previews, indent=2), encoding="utf-8")

    _plot_chunking_figures(df)
    with mlflow_run("ragarena", "phase5_chunking", params={"n_strategies": len(strategies)}) as mlf:
        if mlf is not None:
            q_hyb = df[(df["dataset"] == "qasper") & (df["retriever"] == "hybrid_rrf_bge")]
            best_row = q_hyb.sort_values("ndcg@10", ascending=False).iloc[0]
            mlf.log_metric("qasper_best_chunked_hybrid_ndcg10", float(best_row["ndcg@10"]))

    print("\n=== PHASE 5 QASPER CHUNKING SUMMARY (HYBRID RRF BGE) ===")
    print(
        df[(df["dataset"] == "qasper") & (df["retriever"] == "hybrid_rrf_bge")][
            ["strategy", "n_chunks", "evidence_split_rate", "ndcg@10", "recall@10", "span_recall@10", "latency_p95_ms"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
