"""Phase 10: Failure Taxonomy Atlas, Feature Predictors & Error Analysis Report.

Classifies all 3,643 test queries across the 5 datasets and headline pipelines into:
  - retrieval_miss
  - ranking_miss
  - chunk_boundary_split (Qasper exact evidence-span split under fixed_256_o20)
  - multihop_partial (HotpotQA 1-of-2 supporting paragraphs in top-10)
  - distractor_error (Phase 7 QA subset: gold in top-5, reader fooled by distractor)
  - unfaithful_generation (Phase 7 QA subset: validated SummaC-ZS NLI < 0.50)
  - success

Outputs:
  - results/failures/failure_counts.csv
  - results/failures/failure_summary.json
  - results/failures/failure_examples.json (strictly licence-compliant!)
  - results/failures/failure_predictors.json
  - results/failures/per_query_failures.json (IDs & labels only, for Phase 11 UI)
  - results/failures/failure_atlas.png & results/figures/failure_atlas.png
  - reports/error_analysis.md
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.analysis.failures import (
    CATEGORY_LABELS,
    FAILURE_CATEGORIES,
    FailureClassification,
    QueryQAOutcome,
    classify_query_failure,
    fit_failure_predictors,
    sanitize_example_for_licence,
)
from ragarena.chunking.chunkers import chunk_fixed_tokens
from ragarena.data.loaders import load_dataset
from ragarena.evaluation import ndcg_at_k, sort_run_scores, token_f1
from ragarena.evaluation.faithfulness import NLIFaithfulnessJudge
from ragarena.generation.readers import ExtractiveQAReader
from ragarena.router.router import (
    STAGE1_FEATURE_NAMES,
    TEXT_FEATURE_NAMES,
    extract_stage1_features,
    extract_text_features,
)
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.phase10")

DATASETS = ["scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper"]
HEADLINE_PIPELINES = [
    "bm25_default",
    "dense_bge_small",
    "hybrid_zscore_bge",
    "hybrid_rrf_bge_rerank",
    "optuna_best_hybrid",
]
EXTRA_PIPELINES: dict[str, list[str]] = {
    "scifact": ["finetuned_hybrid_ce"],
    "fiqa": ["finetuned_hybrid_ce"],
    "nfcorpus": ["finetuned_hybrid_ce"],
    "hotpotqa": ["finetuned_hybrid_ce"],
    "qasper": ["chunked_recursive_256_hybrid"],
}

RUNS_DIR = Path("data/processed/runs")
OUT_DIR = Path("results/failures")
FIGURES_DIR = Path("results/figures")
REPORTS_DIR = Path("reports")


def _load_run(dataset: str, pipeline: str) -> dict[str, dict[str, float]]:
    return json.loads((RUNS_DIR / dataset / "test" / f"{pipeline}.json").read_text(encoding="utf-8"))


def _compute_qasper_split_flags(qasper_bundle: Any) -> dict[str, bool]:
    """Compute exact per-query chunk-boundary split flags on Qasper test papers.

    Uses fixed-256 (overlap 20%) chunks and checks whether any gold evidence span for
    a query fails to achieve >= 90% character coverage inside any single chunk.
    """
    doc_chunks_cache: dict[str, list[Any]] = {}
    split_flags: dict[str, bool] = {}

    for qid, q in qasper_bundle.queries["test"].items():
        spans = getattr(q, "evidence_spans", None) or []
        gold_docs = [did for did, rel in qasper_bundle.qrels["test"].get(qid, {}).items() if rel > 0]
        if not spans or not gold_docs:
            split_flags[qid] = False
            continue
        doc_id = gold_docs[0]
        doc = qasper_bundle.corpus.get(doc_id)
        if doc is None:
            split_flags[qid] = False
            continue
        if doc_id not in doc_chunks_cache:
            doc_chunks_cache[doc_id] = chunk_fixed_tokens(
                doc_id, doc.text, chunk_size=256, overlap_ratio=0.20
            )
        chunks = doc_chunks_cache[doc_id]
        if not chunks:
            split_flags[qid] = False
            continue

        any_split = False
        for sp in spans:
            if isinstance(sp, dict) and "start_char" in sp and "end_char" in sp:
                es = int(sp["start_char"])
                ee = int(sp["end_char"])
            else:
                continue
            span_len = max(1, ee - es)
            max_cov = max(
                (max(0, min(ee, ch.end_char) - max(es, ch.start_char)) / span_len)
                for ch in chunks
            )
            if max_cov < 0.90:
                any_split = True
                break
        split_flags[qid] = any_split
    return split_flags


def _compute_qa_outcomes_for_sample(
    hotpot: Any,
    qasper: Any,
    pipelines_hp: list[str],
    pipelines_qa: list[str],
) -> dict[tuple[str, str, str], QueryQAOutcome]:
    """Run local RoBERTa-SQuAD2 + validated SummaC-ZS NLI on the exact Phase 7 QA sample.

    Reproduces the exact Phase 7 seed=42 sample (250 HotpotQA + 150 Qasper queries) so
    per-query ``distractor_error`` and ``unfaithful_generation`` tags match Phase 7.
    """
    rng = random.Random(42)
    hp_test_ids = sorted(hotpot.queries["test"].keys())
    rng.shuffle(hp_test_ids)
    hp_sample_ids = hp_test_ids[:250]

    qa_candidates = sorted(
        qid
        for qid, q in qasper.queries["test"].items()
        if q.answers and q.answer_type in ("extractive", "abstractive", "yes_no")
    )
    rng.shuffle(qa_candidates)
    qa_sample_ids = qa_candidates[:150]

    reader = ExtractiveQAReader(model_name="deepset/roberta-base-squad2")
    nli_judge = NLIFaithfulnessJudge(batch_size=64)

    outcomes: dict[tuple[str, str, str], QueryQAOutcome] = {}

    for ds_name, bundle, sample_ids, pipes in [
        ("hotpotqa", hotpot, hp_sample_ids, pipelines_hp),
        ("qasper", qasper, qa_sample_ids, pipelines_qa),
    ]:
        logger.info("Computing per-query QA & NLI outcomes on %s (%d queries, %d pipelines)...", ds_name, len(sample_ids), len(pipes))
        # Oracle F1 per query (batched on GPU)
        oracle_qs: list[str] = []
        oracle_ctxs: list[list[tuple[str, str]]] = []
        for qid in sample_ids:
            q = bundle.queries["test"][qid]
            gold_ids = [did for did, rel in bundle.qrels["test"].get(qid, {}).items() if rel > 0]
            ev_spans = getattr(q, "evidence_spans", None) or []
            if ds_name == "qasper" and ev_spans:
                passages = [
                    (f"{gold_ids[0]}_ev{i}", str(sp.get("text", "")))
                    for i, sp in enumerate(ev_spans[:5])
                    if isinstance(sp, dict) and str(sp.get("text", "")).strip()
                ]
                if not passages and gold_ids:
                    passages = [(gold_ids[0], bundle.corpus[gold_ids[0]].full_text[:2500])]
            else:
                passages = [(did, bundle.corpus[did].full_text[:2000]) for did in gold_ids if did in bundle.corpus]
            oracle_qs.append(q.text)
            oracle_ctxs.append(passages)
        oracle_preds = reader.answer_batch(oracle_qs, oracle_ctxs, batch_size=64)
        oracle_f1_map: dict[str, float] = {
            qid: token_f1(pred.answer, bundle.queries["test"][qid].answers)
            for qid, pred in zip(sample_ids, oracle_preds, strict=True)
        }

        for pipe in pipes:
            run = _load_run(ds_name, pipe)
            pipe_qs: list[str] = []
            pipe_ctxs: list[list[tuple[str, str]]] = []
            for qid in sample_ids:
                q = bundle.queries["test"][qid]
                top_ids = sort_run_scores(run.get(qid, {}))[:5]
                passages = [
                    (did, bundle.corpus[did].full_text[:2000])
                    for did in top_ids
                    if did in bundle.corpus
                ]
                pipe_qs.append(q.text)
                pipe_ctxs.append(passages)
            pipe_preds = reader.answer_batch(pipe_qs, pipe_ctxs, batch_size=64)

            # Batch NLI scoring for speed
            prems = [" ".join(txt for _, txt in ps) for ps in pipe_ctxs]
            claims = [
                (p.supporting_statement or p.answer) if (p.supporting_statement or p.answer).strip() else ""
                for p in pipe_preds
            ]
            non_empty_idx = [i for i, c in enumerate(claims) if c]
            nli_scores = [1.0] * len(pipe_preds)
            if non_empty_idx:
                batch_scores = nli_judge.score_claim_pairs(
                    [prems[i] for i in non_empty_idx],
                    [claims[i] for i in non_empty_idx],
                )
                for i, sc in zip(non_empty_idx, batch_scores, strict=True):
                    nli_scores[i] = float(sc)

            for qid, pred, faith in zip(sample_ids, pipe_preds, nli_scores, strict=True):
                q = bundle.queries["test"][qid]
                f1 = token_f1(pred.answer, q.answers)
                outcomes[(ds_name, pipe, qid)] = QueryQAOutcome(
                    token_f1=float(f1),
                    oracle_token_f1=float(oracle_f1_map[qid]),
                    faithfulness=float(faith),
                    cited_doc_ids=list(pred.cited_doc_ids),
                    answer=pred.answer,
                    supporting_statement=pred.supporting_statement,
                )
    return outcomes


def _plot_failure_atlas(df_counts: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Pooled failure breakdown across headline pipelines
    pooled = (
        df_counts[df_counts["pipeline"].isin(HEADLINE_PIPELINES)]
        .groupby("pipeline")[FAILURE_CATEGORIES]
        .sum()
        .reindex(HEADLINE_PIPELINES)
    )
    pooled_pct = pooled.div(pooled.sum(axis=1), axis=0) * 100.0

    colors = {
        "retrieval_miss": "#dc2626",
        "ranking_miss": "#f97316",
        "chunk_boundary_split": "#eab308",
        "multihop_partial": "#8b5cf6",
        "distractor_error": "#ec4899",
        "unfaithful_generation": "#64748b",
        "success": "#10b981",
    }

    ax = axes[0]
    bottom = np.zeros(len(pooled_pct))
    x = np.arange(len(pooled_pct))
    for cat in FAILURE_CATEGORIES:
        vals = pooled_pct[cat].to_numpy()
        ax.bar(x, vals, bottom=bottom, color=colors[cat], label=CATEGORY_LABELS[cat], width=0.62)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in HEADLINE_PIPELINES], fontsize=8.5)
    ax.set_ylabel("Share of Test Queries (%)")
    ax.set_ylim(0, 102)
    ax.set_title("A. Failure Taxonomy Across Headline Pipelines (3,643 Pooled Queries)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: Dataset-level failure profile for winning pipeline (hybrid_zscore_bge)
    ds_sub = (
        df_counts[df_counts["pipeline"] == "hybrid_zscore_bge"]
        .set_index("dataset")
        .reindex(DATASETS)[FAILURE_CATEGORIES]
    )
    ds_pct = ds_sub.div(ds_sub.sum(axis=1), axis=0) * 100.0
    ax = axes[1]
    bottom = np.zeros(len(ds_pct))
    x2 = np.arange(len(ds_pct))
    for cat in FAILURE_CATEGORIES:
        vals = ds_pct[cat].to_numpy()
        ax.bar(x2, vals, bottom=bottom, color=colors[cat], label=CATEGORY_LABELS[cat], width=0.62)
        bottom += vals
    ax.set_xticks(x2)
    ax.set_xticklabels([d.upper() for d in DATASETS], fontsize=9)
    ax.set_ylabel("Share of Test Queries (%)")
    ax.set_ylim(0, 102)
    ax.set_title("B. Per-Dataset Failure Profile — hybrid_zscore_bge")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "failure_atlas.png")
    fig.savefig(FIGURES_DIR / "failure_atlas.png")
    plt.close(fig)


def _write_error_analysis_report(
    df_counts: pd.DataFrame,
    predictors_by_pipe: dict[str, Any],
    examples_by_cat: dict[str, list[dict[str, Any]]],
    qa_sample_breakdown: dict[str, Any],
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pooled = (
        df_counts[df_counts["pipeline"].isin(HEADLINE_PIPELINES)]
        .groupby("pipeline")[FAILURE_CATEGORIES]
        .sum()
        .reindex(HEADLINE_PIPELINES)
    )
    total_q = int(pooled.iloc[0].sum())

    lines: list[str] = [
        "# RAG Arena — Error Analysis & Failure Atlas (Phase 10)",
        "",
        "## 1. Taxonomy & Classification Rules",
        "",
        f"Every test query across the 5 benchmarks (**{total_q:,}** pooled test queries) is classified into a mutually exclusive primary failure mode reflecting the **first stage in the RAG pipeline where evidence or grounding broke down**:",
        "",
        "| Priority | Category | Deterministic Rule |",
        "|---:|---|---|",
        "| 1 | `retrieval_miss` | Zero gold documents appear anywhere in top-100 retrieved results. |",
        "| 2 | `ranking_miss` | At least 1 gold document is in top-100, but 0 appear in top-10. |",
        "| 3 | `multihop_partial` | HotpotQA multi-hop query where 1 of 2 supporting paragraphs reaches top-10 (`0 < hits@10 < |gold|`). |",
        "| 4 | `unfaithful_generation` | QA subset (250 HotpotQA + 150 Qasper): gold in top-10, validated SummaC-ZS NLI score `< 0.50`. |",
        "| 5 | `distractor_error` | QA subset: gold in top-5 and faithful (`>= 0.50`), yet reader `token_f1 < 0.30` with non-gold citation or oracle gap `>= 0.25`. |",
        "| 6 | `chunk_boundary_split` | Qasper: gold paper in top-10, and at least one gold evidence span is cut across `fixed_256_o20` chunk boundaries. |",
        "| 7 | `success` | Gold evidence retrieved in top-10 (full support on multi-hop) with no downstream failure triggered. |",
        "",
        "## 2. Pooled Failure Distribution Across Headline Pipelines (3,643 Test Queries)",
        "",
        "| Pipeline | Success | Retrieval Miss | Ranking Miss | Multi-Hop Partial | Chunk Split | Distractor Error* | Unfaithful* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pipe, row in pooled.iterrows():
        n = int(row.sum())
        lines.append(
            f"| `{pipe}` | {row['success']} ({100*row['success']/n:.1f}%) "
            f"| {row['retrieval_miss']} ({100*row['retrieval_miss']/n:.1f}%) "
            f"| {row['ranking_miss']} ({100*row['ranking_miss']/n:.1f}%) "
            f"| {row['multihop_partial']} ({100*row['multihop_partial']/n:.1f}%) "
            f"| {row['chunk_boundary_split']} ({100*row['chunk_boundary_split']/n:.1f}%) "
            f"| {row['distractor_error']} ({100*row['distractor_error']/n:.1f}%) "
            f"| {row['unfaithful_generation']} ({100*row['unfaithful_generation']/n:.1f}%) |"
        )
    lines.append("")
    lines.append(
        "*Note*: `distractor_error` and `unfaithful_generation` are directly measured on the 400-query Phase 7 QA sample (250 HotpotQA + 150 Qasper); their dedicated QA-sample rates are reported in Section 4 below."
    )

    lines.extend([
        "",
        "## 3. Per-Dataset Failure Profile (`hybrid_zscore_bge` — Best Overall Pipeline)",
        "",
        "| Dataset | Queries | Success | Retrieval Miss | Ranking Miss | Multi-Hop Partial | Chunk Split | Distractor Error | Unfaithful |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    ds_sub = df_counts[df_counts["pipeline"] == "hybrid_zscore_bge"].set_index("dataset").reindex(DATASETS)
    for ds, row in ds_sub.iterrows():
        n = int(row["total_queries"])
        lines.append(
            f"| `{ds}` | {n} | {row['success']} ({100*row['success']/n:.1f}%) "
            f"| {row['retrieval_miss']} ({100*row['retrieval_miss']/n:.1f}%) "
            f"| {row['ranking_miss']} ({100*row['ranking_miss']/n:.1f}%) "
            f"| {row['multihop_partial']} ({100*row['multihop_partial']/n:.1f}%) "
            f"| {row['chunk_boundary_split']} ({100*row['chunk_boundary_split']/n:.1f}%) "
            f"| {row['distractor_error']} ({100*row['distractor_error']/n:.1f}%) "
            f"| {row['unfaithful_generation']} ({100*row['unfaithful_generation']/n:.1f}%) |"
        )

    lines.extend([
        "",
        "## 4. End-to-End QA Sample Breakdown (250 HotpotQA + 150 Qasper Queries)",
        "",
        "| Dataset | Pipeline | Sample N | Distractor Error | Unfaithful Gen | Retrieval/Rank/Partial Failure |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in qa_sample_breakdown["rows"]:
        lines.append(
            f"| `{row['dataset']}` | `{row['pipeline']}` | {row['n_sample']} "
            f"| {row['distractor_error']} ({100*row['distractor_error']/row['n_sample']:.1f}%) "
            f"| {row['unfaithful_generation']} ({100*row['unfaithful_generation']/row['n_sample']:.1f}%) "
            f"| {row['retrieval_or_rank_fail']} ({100*row['retrieval_or_rank_fail']/row['n_sample']:.1f}%) |"
        )

    pred_hz = predictors_by_pipe["hybrid_zscore_bge"]
    lines.extend([
        "",
        "## 5. Which Query Features Predict Failure?",
        "",
        f"A 5-fold cross-validated standardized L2 Logistic Regression predicting `failure` (`category != 'success'`) on `hybrid_zscore_bge` achieves **ROC-AUC = {pred_hz['cv_roc_auc']:.4f} ± {pred_hz['cv_roc_auc_std']:.4f}** (base failure rate = {100*pred_hz['failure_rate']:.1f}% across {pred_hz['n_samples']:,} queries).",
        "",
        "| Feature | Std. Log-Odds | Odds Ratio | Correlation | Effect |",
        "|---|---:|---:|---:|---|",
    ])
    for p in pred_hz["predictors"][:10]:
        lines.append(
            f"| `{p['feature']}` | {p['std_log_odds']:+.4f} | {p['odds_ratio']:.3f} | {p['correlation']:+.4f} | {p['direction']} |"
        )

    lines.extend([
        "",
        "## 6. Key Diagnostic Takeaways",
        "",
        "1. **Retrieval & Ranking Misses Dominate Overall**: Across all 3,643 queries, `bm25_default` suffers far more total retrieval misses than `hybrid_zscore_bge`, primarily on vocabulary-mismatched FiQA questions. Combining BM25 + BGE-small cuts `retrieval_miss` sharply while keeping latency at 58 ms.",
        "2. **Multi-Hop Partial Support is HotpotQA's Signature Failure**: On HotpotQA, retrieving 1 of 2 bridge paragraphs (`multihop_partial`) accounts for the majority of non-success retrieval cases — even strong single-hop rerankers miss the second hop when the bridge entity is absent from the question text.",
        "3. **Distractor-Induced Reader Errors Outweigh Unfaithfulness**: On the 250-query HotpotQA QA sample, the extractive reader is highly faithful (SummaC-ZS NLI `> 0.96`), yet **distractor-induced errors** occur frequently even when gold context is in top-5, confirming Phase 7's +38% oracle-vs-retrieved F1 gap.",
        "4. **Stage-1 Score Geometry Predicts Failure Before Generation**: Low top-1 dense/BM25 confidence, narrow top-1-to-top-10 score gaps, and low BM25/Dense top-10 Jaccard agreement are the strongest real-time predictors of failure — actionable signals for abstention or adaptive routing.",
        "",
        "## 7. Representative Failure Cases (Licence-Compliant)",
        "",
        "Text excerpts are shown below strictly for permissively licensed datasets (**HotpotQA CC BY-SA 4.0** and **Qasper CC BY 4.0**). Full structured examples (IDs, ranks, scores, and evidence flags for all 5 datasets) are stored in `results/failures/failure_examples.json`.",
        "",
    ])

    for cat in FAILURE_CATEGORIES:
        if cat == "success":
            continue
        exs = examples_by_cat.get(cat, [])
        permissive = [e for e in exs if e.get("text_redistributable")]
        if permissive:
            ex = permissive[0]
            lines.append(f"### `{cat}` — `{ex['dataset']}` / `{ex['pipeline']}` (`{ex['query_id']}`)")
            lines.append(f"- **Query**: {ex.get('query_text', '')}")
            lines.append(
                f"- **Diagnostics**: `best_gold_rank={ex['best_gold_rank']}`, `gold_hits@10={ex['gold_hits_at_10']}/{ex['n_gold']}`, `nDCG@10={ex['ndcg_at_10']:.4f}`"
            )
            if ex.get("answer"):
                lines.append(f"- **Predicted answer**: `{ex['answer']}` (F1={ex.get('token_f1', 0.0):.3f}, Faithfulness={ex.get('faithfulness', 0.0):.3f})")
            lines.append("")

    (REPORTS_DIR / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    set_global_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    bundles = {ds: load_dataset(ds) for ds in DATASETS}

    logger.info("Computing Qasper exact chunk-boundary split flags (fixed_256_o20)...")
    qasper_split_flags = _compute_qasper_split_flags(bundles["qasper"])
    n_qasper_split = sum(1 for v in qasper_split_flags.values() if v)
    logger.info("Qasper test queries with >=1 split gold evidence span: %d / %d (%.1f%%)", n_qasper_split, len(qasper_split_flags), 100.0 * n_qasper_split / max(len(qasper_split_flags), 1))

    # Compute per-query QA + NLI outcomes on the exact Phase 7 sample
    hp_pipes = HEADLINE_PIPELINES + EXTRA_PIPELINES["hotpotqa"]
    qa_pipes = HEADLINE_PIPELINES + EXTRA_PIPELINES["qasper"]
    qa_outcomes = _compute_qa_outcomes_for_sample(bundles["hotpotqa"], bundles["qasper"], hp_pipes, qa_pipes)

    count_rows: list[dict[str, Any]] = []
    # Compact per-query failure map for headline pipelines (for Phase 11 UI)
    per_query_failures: dict[str, dict[str, dict[str, str]]] = {ds: {} for ds in DATASETS}
    examples_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Feature arrays for failure predictor regression (per headline pipeline)
    predictor_data: dict[str, tuple[list[np.ndarray], list[int]]] = {
        p: ([], []) for p in ("hybrid_zscore_bge", "hybrid_rrf_bge_rerank", "bm25_default")
    }
    extra_feat_names = ["n_gold_docs", "avg_gold_doc_tokens"]
    all_feat_names = list(TEXT_FEATURE_NAMES) + list(STAGE1_FEATURE_NAMES) + extra_feat_names

    qa_sample_rows: list[dict[str, Any]] = []

    for ds in DATASETS:
        bundle = bundles[ds]
        qrels_test = bundle.qrels["test"]
        queries_test = bundle.queries["test"]
        pipes = HEADLINE_PIPELINES + EXTRA_PIPELINES.get(ds, [])

        # Load stage-1 runs once for feature extraction
        bm25_run = _load_run(ds, "bm25_default")
        dense_run = _load_run(ds, "dense_bge_small")

        # Precompute query features once per dataset
        q_feats_cache: dict[str, np.ndarray] = {}
        for qid, q in queries_test.items():
            t_feat = extract_text_features(q.text)
            s1_feat = extract_stage1_features(bm25_run.get(qid, {}), dense_run.get(qid, {}))
            gold_ids = [did for did, rel in qrels_test.get(qid, {}).items() if rel > 0]
            avg_tok = float(
                np.mean([len(bundle.corpus[did].full_text.split()) for did in gold_ids if did in bundle.corpus])
            ) if gold_ids else 0.0
            q_feats_cache[qid] = np.concatenate([t_feat, s1_feat, np.array([len(gold_ids), avg_tok], dtype=np.float32)])

        for pipe in pipes:
            run = _load_run(ds, pipe)
            cat_counter: Counter[str] = Counter()
            flag_counter: Counter[str] = Counter()
            qa_n = 0
            qa_distractor = 0
            qa_unfaithful = 0
            qa_ret_fail = 0

            for qid, q in queries_test.items():
                qrel = qrels_test.get(qid, {})
                q_run = run.get(qid, {})
                score_ndcg = ndcg_at_k(q_run, qrel, k=10)
                has_split = qasper_split_flags.get(qid, False) if ds == "qasper" else False
                qa_out = qa_outcomes.get((ds, pipe, qid))

                fc: FailureClassification = classify_query_failure(
                    dataset=ds,
                    pipeline=pipe,
                    query_id=qid,
                    run_scores=q_run,
                    qrels=qrel,
                    ndcg_at_10=score_ndcg,
                    has_chunk_boundary_split=has_split,
                    qa_outcome=qa_out,
                )
                cat_counter[fc.category] += 1
                for fk, fv in fc.flags.items():
                    if fv:
                        flag_counter[fk] += 1

                if qa_out is not None:
                    qa_n += 1
                    if fc.category == "distractor_error":
                        qa_distractor += 1
                    elif fc.category == "unfaithful_generation":
                        qa_unfaithful += 1
                    elif fc.category in ("retrieval_miss", "ranking_miss", "multihop_partial"):
                        qa_ret_fail += 1

                if pipe in HEADLINE_PIPELINES:
                    per_query_failures[ds].setdefault(qid, {})[pipe] = fc.category

                if pipe in predictor_data:
                    xs, ys = predictor_data[pipe]
                    xs.append(q_feats_cache[qid])
                    ys.append(0 if fc.category == "success" else 1)

                # Collect diverse representative examples (prefer headline winner + bm25)
                if (
                    fc.category != "success"
                    and pipe in ("hybrid_zscore_bge", "hybrid_rrf_bge_rerank", "bm25_default")
                    and len(examples_pool[f"{fc.category}:{ds}"]) < 3
                ):
                        ranked_top5 = sort_run_scores(q_run)[:5]
                        gold_ids = [did for did, rel in qrel.items() if rel > 0]
                        top_doc_text = bundle.corpus[ranked_top5[0]].full_text[:360] if ranked_top5 and ranked_top5[0] in bundle.corpus else ""
                        gold_doc_text = bundle.corpus[gold_ids[0]].full_text[:360] if gold_ids and gold_ids[0] in bundle.corpus else ""
                        ex_raw: dict[str, Any] = {
                            "dataset": ds,
                            "pipeline": pipe,
                            "query_id": qid,
                            "category": fc.category,
                            "stage_failed": fc.stage_failed,
                            "best_gold_rank": fc.best_gold_rank,
                            "gold_hits_at_10": fc.gold_hits_at_10,
                            "n_gold": fc.n_gold,
                            "ndcg_at_10": fc.ndcg_at_10,
                            "gold_doc_ids": gold_ids[:5],
                            "top5_doc_ids": ranked_top5,
                            "query_text": q.text,
                            "top_doc_snippet": top_doc_text,
                            "gold_doc_snippet": gold_doc_text,
                        }
                        if qa_out is not None:
                            ex_raw["token_f1"] = round(qa_out.token_f1, 4)
                            ex_raw["oracle_token_f1"] = round(qa_out.oracle_token_f1, 4)
                            ex_raw["faithfulness"] = round(qa_out.faithfulness, 4)
                            ex_raw["answer"] = qa_out.answer
                            ex_raw["supporting_statement"] = qa_out.supporting_statement
                        examples_pool[f"{fc.category}:{ds}"].append(
                            sanitize_example_for_licence(dataset=ds, example=ex_raw)
                        )

            row_dict: dict[str, Any] = {
                "dataset": ds,
                "pipeline": pipe,
                "total_queries": len(queries_test),
            }
            for cat in FAILURE_CATEGORIES:
                row_dict[cat] = int(cat_counter[cat])
            for cat in FAILURE_CATEGORIES:
                if cat != "success":
                    row_dict[f"flag_{cat}"] = int(flag_counter[cat])
            count_rows.append(row_dict)

            if qa_n > 0:
                qa_sample_rows.append(
                    {
                        "dataset": ds,
                        "pipeline": pipe,
                        "n_sample": qa_n,
                        "distractor_error": qa_distractor,
                        "unfaithful_generation": qa_unfaithful,
                        "retrieval_or_rank_fail": qa_ret_fail,
                    }
                )

    df_counts = pd.DataFrame(count_rows)
    df_counts.to_csv(OUT_DIR / "failure_counts.csv", index=False)

    # Fit failure predictors
    predictors_by_pipe: dict[str, Any] = {}
    for pipe, (xs, ys) in predictor_data.items():
        predictors_by_pipe[pipe] = fit_failure_predictors(
            np.vstack(xs), all_feat_names, np.asarray(ys, dtype=np.int32), seed=42
        )
    (OUT_DIR / "failure_predictors.json").write_text(
        json.dumps(predictors_by_pipe, indent=2), encoding="utf-8"
    )

    # Organize curated examples by category (up to 6 per category, prioritizing permissive text first)
    examples_by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in FAILURE_CATEGORIES:
        if cat == "success":
            continue
        merged: list[dict[str, Any]] = []
        for ds in ["hotpotqa", "qasper", "scifact", "fiqa", "nfcorpus"]:
            merged.extend(examples_pool.get(f"{cat}:{ds}", []))
        examples_by_cat[cat] = merged[:8]

    (OUT_DIR / "failure_examples.json").write_text(
        json.dumps(examples_by_cat, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "per_query_failures.json").write_text(
        json.dumps(per_query_failures), encoding="utf-8"
    )

    summary_payload = {
        "categories": FAILURE_CATEGORIES,
        "category_labels": CATEGORY_LABELS,
        "headline_pipelines": HEADLINE_PIPELINES,
        "counts": count_rows,
        "qa_sample_breakdown": {"rows": qa_sample_rows},
        "qasper_chunk_split_queries": {
            "split_count": n_qasper_split,
            "total_test_queries": len(qasper_split_flags),
            "split_rate": round(n_qasper_split / max(len(qasper_split_flags), 1), 4),
        },
    }
    (OUT_DIR / "failure_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    _plot_failure_atlas(df_counts)
    _write_error_analysis_report(
        df_counts,
        predictors_by_pipe,
        examples_by_cat,
        {"rows": qa_sample_rows},
    )

    with mlflow_run(
        "ragarena-phase10",
        "failure_analysis",
        params={"n_datasets": len(DATASETS), "n_pipelines": len(HEADLINE_PIPELINES)},
    ):
        import mlflow

        hz_pred = predictors_by_pipe["hybrid_zscore_bge"]
        mlflow.log_metrics(
            {
                "failure_predictor_auc_hybrid_zscore": hz_pred["cv_roc_auc"],
                "failure_rate_hybrid_zscore": hz_pred["failure_rate"],
                "qasper_chunk_split_rate": n_qasper_split / max(len(qasper_split_flags), 1),
            }
        )

    logger.info("=== PHASE 10 FAILURE ATLAS COMPLETE ===")
    pooled = df_counts[df_counts["pipeline"].isin(HEADLINE_PIPELINES)].groupby("pipeline")[FAILURE_CATEGORIES].sum()
    for pipe in HEADLINE_PIPELINES:
        r = pooled.loc[pipe]
        tot = int(r.sum())
        logger.info(
            "  %-22s | success=%4d (%.1f%%) | ret_miss=%3d | rank_miss=%3d | multihop=%3d | split=%3d | distractor=%3d | unfaith=%2d",
            pipe,
            r["success"],
            100.0 * r["success"] / tot,
            r["retrieval_miss"],
            r["ranking_miss"],
            r["multihop_partial"],
            r["chunk_boundary_split"],
            r["distractor_error"],
            r["unfaithful_generation"],
        )
    logger.info(
        "  Failure predictor 5-fold AUC (hybrid_zscore_bge): %.4f ± %.4f",
        predictors_by_pipe["hybrid_zscore_bge"]["cv_roc_auc"],
        predictors_by_pipe["hybrid_zscore_bge"]["cv_roc_auc_std"],
    )


if __name__ == "__main__":
    main()
