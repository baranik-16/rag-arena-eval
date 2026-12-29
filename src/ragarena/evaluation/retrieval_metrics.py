"""From-scratch Information Retrieval evaluation metrics with graded relevance support."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

GainType = Literal["linear", "exponential"]


def deduplicate_ranking(ranked_doc_ids: Sequence[str]) -> list[str]:
    """Return doc IDs preserving first-occurrence rank order."""
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in ranked_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def sort_run_scores(scores: Mapping[str, float]) -> list[str]:
    """Deterministically sort {doc_id: score} descending by score, breaking ties by doc_id."""
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: (-float(kv[1]), kv[0]))]


def _positive_qrel(qrel: Mapping[str, int | float]) -> dict[str, float]:
    return {doc_id: float(rel) for doc_id, rel in qrel.items() if float(rel) > 0.0}


def recall_at_k(ranked: Sequence[str], qrel: Mapping[str, int | float], k: int) -> float:
    """Fraction of relevant documents retrieved in the top-k results."""
    pos = _positive_qrel(qrel)
    if not pos or k <= 0:
        return 0.0
    top_k = deduplicate_ranking(ranked)[:k]
    hits = sum(1 for d in top_k if d in pos)
    return hits / len(pos)


def success_at_k(ranked: Sequence[str], qrel: Mapping[str, int | float], k: int) -> float:
    """1.0 if at least one relevant document appears in top-k (HitRate@k), else 0.0."""
    pos = _positive_qrel(qrel)
    if not pos or k <= 0:
        return 0.0
    top_k = deduplicate_ranking(ranked)[:k]
    return 1.0 if any(d in pos for d in top_k) else 0.0


def full_support_recall_at_k(
    ranked: Sequence[str], qrel: Mapping[str, int | float], k: int
) -> float:
    """1.0 iff EVERY relevant document in qrel is retrieved within top-k (multi-hop QA)."""
    pos = _positive_qrel(qrel)
    if not pos or k <= 0:
        return 0.0
    top_k_set = set(deduplicate_ranking(ranked)[:k])
    return 1.0 if all(d in top_k_set for d in pos) else 0.0


def mrr_at_k(ranked: Sequence[str], qrel: Mapping[str, int | float], k: int | None = 10) -> float:
    """Reciprocal rank (1 / rank) of the first relevant document within top-k."""
    pos = _positive_qrel(qrel)
    if not pos:
        return 0.0
    dedup = deduplicate_ranking(ranked)
    cutoff = dedup if k is None else dedup[: max(0, k)]
    for idx, doc_id in enumerate(cutoff, start=1):
        if doc_id in pos:
            return 1.0 / idx
    return 0.0


def average_precision(
    ranked: Sequence[str], qrel: Mapping[str, int | float], k: int | None = None
) -> float:
    """Average Precision (AP@k) using standard TREC / BEIR denominator |relevant|."""
    pos = _positive_qrel(qrel)
    if not pos:
        return 0.0
    dedup = deduplicate_ranking(ranked)
    cutoff = dedup if k is None else dedup[: max(0, k)]
    hits = 0
    prec_sum = 0.0
    for idx, doc_id in enumerate(cutoff, start=1):
        if doc_id in pos:
            hits += 1
            prec_sum += hits / idx
    return prec_sum / len(pos)


def _dcg(rels: Sequence[float], gain_type: GainType = "exponential") -> float:
    total = 0.0
    for idx, rel in enumerate(rels, start=1):
        if rel <= 0.0:
            continue
        gain = (2.0**rel - 1.0) if gain_type == "exponential" else rel
        total += gain / math.log2(idx + 1.0)
    return total


def ndcg_at_k(
    ranked: Sequence[str],
    qrel: Mapping[str, int | float],
    k: int = 10,
    gain_type: GainType = "exponential",
) -> float:
    """Normalized Discounted Cumulative Gain at cutoff k with graded relevance support.

    Args:
        ranked: Ordered sequence of retrieved document IDs.
        qrel: Mapping of doc_id -> non-negative relevance grade.
        k: Rank cutoff.
        gain_type: "exponential" for (2^rel - 1) / log2(i + 1) (Burges / BEIR / trec_eval
            default) or "linear" for rel / log2(i + 1) (Järvelin-Kekäläinen / ranx default).
    """
    pos = _positive_qrel(qrel)
    if not pos or k <= 0:
        return 0.0
    top_k = deduplicate_ranking(ranked)[:k]
    actual_rels = [pos.get(d, 0.0) for d in top_k]
    dcg = _dcg(actual_rels, gain_type=gain_type)
    if dcg == 0.0:
        return 0.0
    ideal_rels = sorted(pos.values(), reverse=True)[:k]
    idcg = _dcg(ideal_rels, gain_type=gain_type)
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_run(
    qrels: Mapping[str, Mapping[str, int | float]],
    run: Mapping[str, Mapping[str, float] | Sequence[str]],
    ks: Sequence[int] = (1, 3, 5, 10, 20, 100),
    gain_type: GainType = "exponential",
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Evaluate a retrieval run over all queries in qrels.

    Args:
        qrels: {query_id: {doc_id: relevance_grade}}.
        run: {query_id: {doc_id: score}} or {query_id: [doc_id, ...]}.
        ks: Cutoffs for Recall@k, Success@k, and FullSupportRecall@k.
        gain_type: Gain function for nDCG ("exponential" matches BEIR / trec_eval / ranx ndcg_burges).

    Returns:
        Tuple of:
          - macro_metrics: {metric_name: mean_across_queries}
          - per_query_metrics: {metric_name: {query_id: score}}
    """
    metric_names: list[str] = ["ndcg@10", "mrr@10", "map", "map@100"]
    for k in ks:
        metric_names.extend([f"recall@{k}", f"success@{k}", f"full_support_recall@{k}"])

    per_query: dict[str, dict[str, float]] = {m: {} for m in metric_names}

    for qid, qrel in qrels.items():
        raw_entry = run.get(qid, ())
        ranked = sort_run_scores(raw_entry) if isinstance(raw_entry, Mapping) else list(raw_entry)

        per_query["ndcg@10"][qid] = ndcg_at_k(ranked, qrel, k=10, gain_type=gain_type)
        per_query["mrr@10"][qid] = mrr_at_k(ranked, qrel, k=10)
        per_query["map"][qid] = average_precision(ranked, qrel, k=None)
        per_query["map@100"][qid] = average_precision(ranked, qrel, k=100)

        for k in ks:
            per_query[f"recall@{k}"][qid] = recall_at_k(ranked, qrel, k=k)
            per_query[f"success@{k}"][qid] = success_at_k(ranked, qrel, k=k)
            per_query[f"full_support_recall@{k}"][qid] = full_support_recall_at_k(
                ranked, qrel, k=k
            )

    n = len(qrels)
    macro: dict[str, float] = {
        m: (sum(scores.values()) / n if n > 0 else 0.0) for m, scores in per_query.items()
    }
    return macro, per_query
