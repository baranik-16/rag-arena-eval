"""Phase 10: Failure taxonomy classification and query-feature failure predictors.

Every test query for a given (dataset, pipeline) is assigned a deterministic primary
failure category from the 6 documented failure modes (plus ``success``), evaluated in
strict causal pipeline order (first stage where the pipeline failed):

1. ``retrieval_miss``:
   Zero relevant (gold) documents appear anywhere in the top-100 retrieved list.
2. ``ranking_miss``:
   At least one gold document is retrieved in top-100, but zero gold documents appear
   in the top-10 cutoff.
3. ``multihop_partial`` (HotpotQA multi-hop queries with >=2 gold paragraphs):
   At least one supporting paragraph reaches top-10, but NOT all required supporting
   paragraphs are retrieved in top-10 (``0 < hits@10 < |gold|``).
4. ``chunk_boundary_split`` (Qasper full-text papers):
   Gold document reaches top-10, but at least one gold evidence span in the paper is
   severed across fixed-window chunk boundaries (measured with ``fixed_256_o20``).
5. ``unfaithful_generation`` (Phase 7 QA sample subset):
   Gold evidence reaches top-10, yet the validated SummaC-ZS NLI judge scores the
   generated/extracted answer claim below ``0.50``.
6. ``distractor_error`` (Phase 7 QA sample subset):
   Gold evidence reaches top-5 and the answer is faithful (``>= 0.50``), yet the
   reader produces a low-accuracy answer (``token_f1 < 0.30``) because a distractor
   passage misled extraction (either citing a non-gold doc or trailing oracle F1 by
   ``>= 0.25``).
7. ``success``:
   Gold evidence reaches top-10 (full support on multi-hop) with none of the above
   failures triggered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from ragarena.evaluation import sort_run_scores

FAILURE_CATEGORIES: list[str] = [
    "retrieval_miss",
    "ranking_miss",
    "chunk_boundary_split",
    "multihop_partial",
    "distractor_error",
    "unfaithful_generation",
    "success",
]

CATEGORY_LABELS: dict[str, str] = {
    "retrieval_miss": "Retrieval Miss (not in top-100)",
    "ranking_miss": "Ranking Miss (rank 11–100)",
    "chunk_boundary_split": "Chunk-Boundary Split",
    "multihop_partial": "Multi-Hop Partial Support",
    "distractor_error": "Distractor-Induced Error",
    "unfaithful_generation": "Unfaithful Generation",
    "success": "Success",
}

PERMISSIVE_TEXT_DATASETS: set[str] = {"hotpotqa", "qasper"}


@dataclass(frozen=True)
class QueryQAOutcome:
    """Optional Phase 7 end-to-end QA + faithfulness outcome for a single query."""

    token_f1: float
    oracle_token_f1: float
    faithfulness: float
    cited_doc_ids: list[str]
    answer: str = ""
    supporting_statement: str = ""


@dataclass(frozen=True)
class FailureClassification:
    """Deterministic failure classification for one (dataset, pipeline, query_id)."""

    dataset: str
    pipeline: str
    query_id: str
    category: str
    stage_failed: str
    best_gold_rank: int | None
    gold_hits_at_10: int
    n_gold: int
    ndcg_at_10: float
    flags: dict[str, bool]


def classify_query_failure(
    *,
    dataset: str,
    pipeline: str,
    query_id: str,
    run_scores: dict[str, float],
    qrels: dict[str, int],
    ndcg_at_10: float,
    has_chunk_boundary_split: bool = False,
    qa_outcome: QueryQAOutcome | None = None,
    top_k: int = 10,
    candidate_k: int = 100,
) -> FailureClassification:
    """Assign a primary failure category + secondary diagnostic flags to one query."""
    gold_ids = {did for did, rel in qrels.items() if rel > 0}
    n_gold = len(gold_ids)
    ranked = sort_run_scores(run_scores)[:candidate_k]
    top_ids = ranked[:top_k]
    top5_ids = ranked[:5]

    best_gold_rank: int | None = None
    for idx, did in enumerate(ranked, start=1):
        if did in gold_ids:
            best_gold_rank = idx
            break

    gold_hits_at_10 = sum(1 for did in top_ids if did in gold_ids)
    gold_hits_at_5 = sum(1 for did in top5_ids if did in gold_ids)

    is_retrieval_miss = best_gold_rank is None
    is_ranking_miss = (best_gold_rank is not None) and (gold_hits_at_10 == 0)
    is_multihop_partial = (
        dataset == "hotpotqa" and n_gold >= 2 and 0 < gold_hits_at_10 < n_gold
    )
    is_chunk_split = (
        dataset == "qasper" and gold_hits_at_10 > 0 and has_chunk_boundary_split
    )

    is_unfaithful = False
    is_distractor = False
    if qa_outcome is not None and gold_hits_at_10 > 0:
        if qa_outcome.faithfulness < 0.50:
            is_unfaithful = True
        else:
            cited_non_gold = bool(qa_outcome.cited_doc_ids) and not any(
                cid in gold_ids for cid in qa_outcome.cited_doc_ids
            )
            oracle_gap = qa_outcome.oracle_token_f1 - qa_outcome.token_f1
            if gold_hits_at_5 > 0 and qa_outcome.token_f1 < 0.30 and (
                cited_non_gold or oracle_gap >= 0.25
            ):
                is_distractor = True

    flags = {
        "retrieval_miss": is_retrieval_miss,
        "ranking_miss": is_ranking_miss,
        "multihop_partial": is_multihop_partial,
        "chunk_boundary_split": is_chunk_split,
        "unfaithful_generation": is_unfaithful,
        "distractor_error": is_distractor,
    }

    # Priority order reflects first causal failure stage in the RAG pipeline
    if is_retrieval_miss:
        category, stage = "retrieval_miss", "retrieval"
    elif is_ranking_miss:
        category, stage = "ranking_miss", "ranking"
    elif is_multihop_partial:
        category, stage = "multihop_partial", "multihop_retrieval"
    elif is_unfaithful:
        category, stage = "unfaithful_generation", "generation"
    elif is_distractor:
        category, stage = "distractor_error", "reader"
    elif is_chunk_split:
        category, stage = "chunk_boundary_split", "chunking"
    else:
        category, stage = "success", "none"

    return FailureClassification(
        dataset=dataset,
        pipeline=pipeline,
        query_id=query_id,
        category=category,
        stage_failed=stage,
        best_gold_rank=best_gold_rank,
        gold_hits_at_10=gold_hits_at_10,
        n_gold=n_gold,
        ndcg_at_10=round(float(ndcg_at_10), 5),
        flags=flags,
    )


def fit_failure_predictors(
    features: np.ndarray,
    feature_names: list[str],
    is_failure: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a standardized L2 Logistic Regression predicting pipeline failure.

    Returns 5-fold stratified ROC-AUC, failure base rate, standardized log-odds
    coefficients, and Pearson point-biserial correlations per feature.
    """
    y = np.asarray(is_failure, dtype=np.int32)
    x = np.nan_to_num(np.asarray(features, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    base_rate = float(y.mean()) if len(y) else 0.0

    scaler = StandardScaler()
    x_s = scaler.fit_transform(x)

    if len(np.unique(y)) < 2:
        return {
            "n_samples": int(len(y)),
            "failure_rate": round(base_rate, 5),
            "cv_roc_auc": 0.5,
            "cv_roc_auc_std": 0.0,
            "predictors": [],
        }

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = cross_val_score(clf, x_s, y, cv=skf, scoring="roc_auc")
    clf.fit(x_s, y)

    coefs = clf.coef_[0]
    predictors: list[dict[str, Any]] = []
    for i, name in enumerate(feature_names):
        col = x[:, i]
        std = float(np.std(col))
        corr = float(np.corrcoef(col, y)[0, 1]) if std > 1e-12 else 0.0
        coef = float(coefs[i])
        predictors.append(
            {
                "feature": name,
                "std_log_odds": round(coef, 4),
                "odds_ratio": round(float(np.exp(np.clip(coef, -10.0, 10.0))), 4),
                "correlation": round(corr, 4),
                "direction": "increases_failure" if coef > 0 else "reduces_failure",
            }
        )
    predictors.sort(key=lambda r: abs(r["std_log_odds"]), reverse=True)

    return {
        "n_samples": int(len(y)),
        "failure_rate": round(base_rate, 5),
        "cv_roc_auc": round(float(np.mean(aucs)), 5),
        "cv_roc_auc_std": round(float(np.std(aucs)), 5),
        "predictors": predictors,
    }


def sanitize_example_for_licence(
    *,
    dataset: str,
    example: dict[str, Any],
) -> dict[str, Any]:
    """Strip raw query/document text for datasets whose licence forbids redistribution."""
    if dataset in PERMISSIVE_TEXT_DATASETS:
        return {**example, "text_redistributable": True}
    cleaned = {
        k: v
        for k, v in example.items()
        if k not in {"query_text", "top_doc_snippet", "gold_doc_snippet", "answer", "supporting_statement"}
    }
    cleaned["text_redistributable"] = False
    cleaned["licence_note"] = (
        f"Raw text omitted in committed demo pack per {dataset} dataset licence; "
        "hydrate locally from data/raw/."
    )
    return cleaned
