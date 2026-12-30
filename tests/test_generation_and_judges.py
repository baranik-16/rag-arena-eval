"""Unit tests for Phase 7 generation, faithfulness claim splitting, and judge validation."""

from __future__ import annotations

import numpy as np

from ragarena.data.loaders import DatasetBundle, Document
from ragarena.evaluation.faithfulness import LexicalOverlapJudge, split_claims
from ragarena.evaluation.judge_validation import (
    build_perturbation_benchmark,
    evaluate_judge_on_benchmark,
    inter_judge_agreement,
)


def test_split_claims_and_lexical_judge() -> None:
    claims = split_claims("Aspirin lowers heart attack risk. It inhibits platelet aggregation.")
    assert len(claims) == 2

    judge = LexicalOverlapJudge()
    scores = judge.score_claim_pairs(
        ["Aspirin lowers heart attack risk in clinical trials.", "Index funds diversify equity risk."],
        ["Aspirin lowers heart attack risk.", "Aspirin lowers heart attack risk."],
    )
    assert scores[0] > 0.8
    assert scores[1] < 0.3


def test_perturbation_benchmark_builder_and_eval() -> None:
    docs = {
        f"d{i}": Document(
            doc_id=f"d{i}",
            title=f"Article {i}",
            text=(
                f"In {1990 + i}, Professor Alpha{i} published a landmark study in Journal{i} "
                f"showing that Method{i} is effective for task {i}. "
                f"The experiment was replicated across {10 + i} laboratories in Europe."
            ),
        )
        for i in range(60)
    }
    bundle = DatasetBundle(
        name="toy",
        corpus=docs,
        queries={"train": {}, "dev": {}, "test": {}},
        qrels={"train": {}, "dev": {}, "test": {}},
        licence_info={"allow_text_redistribution": True},
    )
    cases = build_perturbation_benchmark(bundle, n_per_perturbation=4, seed=42)
    assert len(cases) == 32  # 16 faithful + 4*4 unfaithful
    labels = [c.label for c in cases]
    assert sum(labels) == 16

    # Perfect oracle scores -> AUC = 1.0, validated = True
    oracle_scores = np.array([0.95 if c.label == 1 else 0.05 for c in cases])
    rep = evaluate_judge_on_benchmark("oracle", oracle_scores, cases)
    assert rep["roc_auc"] == 1.0
    assert rep["validated"] is True

    agr = inter_judge_agreement(oracle_scores, oracle_scores)
    assert agr["cohens_kappa"] == 1.0
