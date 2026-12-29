"""Comprehensive unit and ranx-parity tests for the from-scratch evaluation library."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("IR_DATASETS_HOME", str(Path("data/processed/.ir_datasets").resolve()))
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

from ragarena.evaluation import (
    average_precision,
    bootstrap_ci,
    citation_metrics,
    compare_systems,
    context_precision_at_k,
    context_recall_at_k,
    deduplicate_ranking,
    evaluate_run,
    exact_match,
    full_support_recall_at_k,
    holm_bonferroni,
    mrr_at_k,
    ndcg_at_k,
    normalize_answer,
    paired_bootstrap_test,
    paired_effect_sizes,
    recall_at_k,
    sort_run_scores,
    success_at_k,
    token_f1,
    wilcoxon_paired_test,
    win_tie_loss,
)


def test_hand_computed_retrieval_metrics() -> None:
    qrel = {"d2": 2, "d5": 1}
    ranked = ["d1", "d2", "d3", "d5", "d4"]

    assert recall_at_k(ranked, qrel, 1) == 0.0
    assert recall_at_k(ranked, qrel, 2) == 0.5
    assert recall_at_k(ranked, qrel, 5) == 1.0

    assert success_at_k(ranked, qrel, 1) == 0.0
    assert success_at_k(ranked, qrel, 2) == 1.0

    assert full_support_recall_at_k(ranked, qrel, 3) == 0.0
    assert full_support_recall_at_k(ranked, qrel, 4) == 1.0

    assert mrr_at_k(ranked, qrel, 10) == pytest.approx(0.5)
    assert mrr_at_k(ranked, qrel, 1) == 0.0

    # AP: hits at rank 2 (P=1/2) and rank 4 (P=2/4) -> (0.5 + 0.5) / 2 = 0.5
    assert average_precision(ranked, qrel) == pytest.approx(0.5)

    # Exponential nDCG@5:
    dcg_exp = (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(5)
    idcg_exp = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert ndcg_at_k(ranked, qrel, k=5, gain_type="exponential") == pytest.approx(dcg_exp / idcg_exp)

    # Linear nDCG@5:
    dcg_lin = 2 / math.log2(3) + 1 / math.log2(5)
    idcg_lin = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranked, qrel, k=5, gain_type="linear") == pytest.approx(dcg_lin / idcg_lin)


def test_retrieval_edge_cases() -> None:
    # Empty qrel / zero-relevance docs only
    assert recall_at_k(["d1", "d2"], {}, 5) == 0.0
    assert ndcg_at_k(["d1", "d2"], {"d1": 0}, 5) == 0.0
    assert mrr_at_k(["d1"], {"d1": 0}, 10) == 0.0
    assert average_precision([], {"d1": 1}) == 0.0

    # Duplicate doc IDs in ranked list should not double-count relevance
    assert deduplicate_ranking(["d1", "d1", "d2", "d1"]) == ["d1", "d2"]
    assert recall_at_k(["d1", "d1", "d1"], {"d1": 1, "d2": 1}, 3) == pytest.approx(0.5)
    assert ndcg_at_k(["d1", "d1"], {"d1": 1}, 2) == pytest.approx(1.0)

    # Deterministic tie-breaking by doc_id ascending
    assert sort_run_scores({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]


def test_rag_metrics() -> None:
    assert normalize_answer("The Quick, Brown Fox!") == "quick brown fox"
    assert exact_match("The United States.", ["United States", "USA"]) == 1.0
    assert exact_match("Canada", ["United States"]) == 0.0
    assert token_f1("Barack Obama", ["Barack Hussein Obama"]) == pytest.approx(0.8)
    assert token_f1("", ["something"]) == 0.0

    # Context precision & recall
    qrel = {"d2": 1, "d4": 1}
    ranked = ["d1", "d2", "d3", "d4", "d5"]
    # Hits at rank 2 (P=1/2) and rank 4 (P=2/4) -> mean = 0.5
    assert context_precision_at_k(ranked, qrel, k=5) == pytest.approx(0.5)
    assert context_recall_at_k(ranked, qrel, k=5) == pytest.approx(1.0)
    assert context_recall_at_k(ranked, qrel, k=3) == pytest.approx(0.5)

    cit = citation_metrics(["d1", "d2"], ["d2", "d3"])
    assert cit["citation_precision"] == pytest.approx(0.5)
    assert cit["citation_recall"] == pytest.approx(0.5)
    assert cit["citation_f1"] == pytest.approx(0.5)


def test_stats_bootstrap_holm_and_paired_tests() -> None:
    ci = bootstrap_ci([0.2, 0.4, 0.6, 0.8, 1.0], n_resamples=1000, seed=42)
    assert ci.mean == pytest.approx(0.6)
    assert ci.ci_low < ci.mean < ci.ci_high

    # Identical systems -> p = 1.0, delta = 0
    same = paired_bootstrap_test([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], seed=42)
    assert same["delta"] == 0.0
    assert same["p_value"] == 1.0
    assert wilcoxon_paired_test([0.5, 0.6], [0.5, 0.6])["p_value"] == 1.0

    # Clear improvement -> small p-value, positive effect size
    rng = np.random.default_rng(42)
    a = rng.uniform(0.2, 0.5, size=80)
    b = a + 0.15
    comp = compare_systems({f"q{i}": float(a[i]) for i in range(80)}, {f"q{i}": float(b[i]) for i in range(80)})
    assert comp["delta"] == pytest.approx(0.15)
    assert comp["p_bootstrap"] < 0.01
    assert comp["p_wilcoxon"] < 0.01
    assert comp["wins_b"] == 80
    assert comp["losses_b"] == 0

    eff = paired_effect_sizes(a, b)
    assert eff["cliffs_delta"] > 0.5
    assert win_tie_loss([1, 2, 3], [2, 2, 1]) == {"wins_b": 1, "ties": 1, "losses_b": 1}

    # Holm-Bonferroni hand-computed check: [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotonic max -> 0.06
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_ranx_parity_graded_and_binary() -> None:
    from ranx import Qrels, Run
    from ranx import evaluate as ranx_evaluate

    rng = random.Random(123)
    docs = [f"d{i}" for i in range(40)]
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, dict[str, float]] = {}

    for qi in range(50):
        qid = f"q{qi}"
        rel_docs = rng.sample(docs, rng.randint(1, 5))
        qrels[qid] = {d: rng.randint(1, 3) for d in rel_docs}
        ret = rng.sample(docs, 20)
        run[qid] = {d: float(50.0 - idx) for idx, d in enumerate(ret)}

    our_macro, _ = evaluate_run(qrels, run, ks=(1, 5, 10), gain_type="exponential")
    lin_ndcg10 = sum(
        ndcg_at_k(sort_run_scores(run[q]), qrels[q], k=10, gain_type="linear") for q in qrels
    ) / len(qrels)

    rx = ranx_evaluate(
        Qrels(qrels),
        Run(run),
        ["ndcg_burges@10", "ndcg@10", "mrr@10", "map@100", "recall@5", "recall@10", "hit_rate@10"],
        make_comparable=True,
    )

    assert abs(our_macro["ndcg@10"] - float(rx["ndcg_burges@10"])) <= 1e-6
    assert abs(lin_ndcg10 - float(rx["ndcg@10"])) <= 1e-6
    assert abs(our_macro["mrr@10"] - float(rx["mrr@10"])) <= 1e-6
    assert abs(our_macro["map@100"] - float(rx["map@100"])) <= 1e-6
    assert abs(our_macro["recall@5"] - float(rx["recall@5"])) <= 1e-6
    assert abs(our_macro["recall@10"] - float(rx["recall@10"])) <= 1e-6
    assert abs(our_macro["success@10"] - float(rx["hit_rate@10"])) <= 1e-6
