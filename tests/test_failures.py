"""Unit tests for Phase 10 failure taxonomy, predictors, and licence sanitizer."""

from __future__ import annotations

import numpy as np

from ragarena.analysis.failures import (
    QueryQAOutcome,
    classify_query_failure,
    fit_failure_predictors,
    sanitize_example_for_licence,
)


def test_classify_all_six_failure_modes_and_success() -> None:
    qrels_single = {"d_gold": 1}
    qrels_mh = {"d1": 1, "d2": 1}

    # 1. retrieval_miss
    r1 = classify_query_failure(
        dataset="scifact",
        pipeline="bm25_default",
        query_id="q1",
        run_scores={f"d{i}": 10.0 - i for i in range(1, 20)},
        qrels=qrels_single,
        ndcg_at_10=0.0,
    )
    assert r1.category == "retrieval_miss"
    assert r1.best_gold_rank is None

    # 2. ranking_miss (rank 15)
    run_rank15 = {f"d{i}": 100.0 - i for i in range(1, 15)}
    run_rank15["d_gold"] = 50.0
    r2 = classify_query_failure(
        dataset="scifact",
        pipeline="bm25_default",
        query_id="q2",
        run_scores=run_rank15,
        qrels=qrels_single,
        ndcg_at_10=0.0,
    )
    assert r2.category == "ranking_miss"
    assert r2.best_gold_rank == 15

    # 3. multihop_partial (1 of 2 in top-10)
    r3 = classify_query_failure(
        dataset="hotpotqa",
        pipeline="hybrid_zscore_bge",
        query_id="q3",
        run_scores={"d1": 1.0, "other": 0.9},
        qrels=qrels_mh,
        ndcg_at_10=0.613,
    )
    assert r3.category == "multihop_partial"
    assert r3.gold_hits_at_10 == 1

    # 4. unfaithful_generation
    r4 = classify_query_failure(
        dataset="hotpotqa",
        pipeline="hybrid_zscore_bge",
        query_id="q4",
        run_scores={"d1": 1.0, "d2": 0.9},
        qrels=qrels_mh,
        ndcg_at_10=1.0,
        qa_outcome=QueryQAOutcome(
            token_f1=0.2,
            oracle_token_f1=0.8,
            faithfulness=0.12,
            cited_doc_ids=["d1"],
        ),
    )
    assert r4.category == "unfaithful_generation"

    # 5. distractor_error
    r5 = classify_query_failure(
        dataset="hotpotqa",
        pipeline="hybrid_zscore_bge",
        query_id="q5",
        run_scores={"d1": 1.0, "d2": 0.9, "dist": 0.8},
        qrels=qrels_mh,
        ndcg_at_10=1.0,
        qa_outcome=QueryQAOutcome(
            token_f1=0.0,
            oracle_token_f1=0.8,
            faithfulness=0.95,
            cited_doc_ids=["dist"],
        ),
    )
    assert r5.category == "distractor_error"

    # 6. chunk_boundary_split (Qasper)
    r6 = classify_query_failure(
        dataset="qasper",
        pipeline="hybrid_zscore_bge",
        query_id="q6",
        run_scores={"d_gold": 1.0},
        qrels=qrels_single,
        ndcg_at_10=1.0,
        has_chunk_boundary_split=True,
    )
    assert r6.category == "chunk_boundary_split"

    # 7. success
    r7 = classify_query_failure(
        dataset="hotpotqa",
        pipeline="hybrid_zscore_bge",
        query_id="q7",
        run_scores={"d1": 1.0, "d2": 0.9},
        qrels=qrels_mh,
        ndcg_at_10=1.0,
        qa_outcome=QueryQAOutcome(
            token_f1=0.85,
            oracle_token_f1=0.9,
            faithfulness=0.97,
            cited_doc_ids=["d1"],
        ),
    )
    assert r7.category == "success"


def test_licence_sanitizer_strips_non_permissive_text() -> None:
    raw = {
        "dataset": "fiqa",
        "query_id": "123",
        "query_text": "Private financial question",
        "top_doc_snippet": "Passage text",
        "gold_doc_snippet": "Gold text",
        "ndcg_at_10": 0.0,
    }
    cleaned = sanitize_example_for_licence(dataset="fiqa", example=raw)
    assert cleaned["text_redistributable"] is False
    assert "query_text" not in cleaned
    assert "top_doc_snippet" not in cleaned
    assert "gold_doc_snippet" not in cleaned

    kept = sanitize_example_for_licence(dataset="hotpotqa", example={**raw, "dataset": "hotpotqa"})
    assert kept["text_redistributable"] is True
    assert kept["query_text"] == "Private financial question"


def test_fit_failure_predictors_signal() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 3))
    logits = 2.0 * x[:, 0] - 1.5 * x[:, 1]
    y = (logits + rng.normal(scale=0.5, size=200) > 0).astype(np.int32)
    res = fit_failure_predictors(x, ["f_pos", "f_neg", "f_noise"], y, seed=42)
    assert res["cv_roc_auc"] > 0.85
    assert res["predictors"][0]["feature"] in ("f_pos", "f_neg")
