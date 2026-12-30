"""Unit tests for Phase 9 learned query router feature extraction and utility routing."""

from __future__ import annotations

import numpy as np

from ragarena.router.router import (
    STAGE1_FEATURE_NAMES,
    TEXT_FEATURE_NAMES,
    MLPUtilityRouter,
    MultiOutputUtilityRouter,
    evaluate_routing_choices,
    extract_stage1_features,
    extract_text_features,
    select_strategy_with_penalty,
)


def test_feature_extractors_and_dimensions() -> None:
    tf = extract_text_features("How does BGE-small compare versus BM25 in 2024?")
    assert tf.shape == (len(TEXT_FEATURE_NAMES),)
    assert tf[3] == 1.0  # has_qmark
    assert tf[5] == 1.0  # has_digits
    assert tf[8] == 1.0  # has_comparison_cue

    sf = extract_stage1_features(
        {"d1": 12.0, "d2": 8.0, "d3": 4.0},
        {"d1": 0.9, "d4": 0.7, "d2": 0.5},
    )
    assert sf.shape == (len(STAGE1_FEATURE_NAMES),)
    assert sf[-1] == 1.0  # bm25 & dense agree on top-1 d1
    assert 0.0 < sf[-2] <= 1.0  # Jaccard


def test_utility_routers_and_latency_penalty() -> None:
    rng = np.random.default_rng(42)
    n = 200
    x = rng.normal(size=(n, 12)).astype(np.float32)
    embs = rng.normal(size=(n, 16)).astype(np.float32)
    # Construct separable quality signal: strategy 0 wins when x[:,0] > 0, strategy 3 wins when x[:,0] < 0
    y = np.zeros((n, 4), dtype=np.float32)
    y[:, 0] = np.where(x[:, 0] > 0, 0.9, 0.2)
    y[:, 1] = 0.5
    y[:, 2] = 0.6
    y[:, 3] = np.where(x[:, 0] <= 0, 0.95, 0.25)

    for mtype in ("ridge", "lightgbm"):
        router = MultiOutputUtilityRouter(model_type=mtype, n_pca=4, seed=42).fit(x[:140], y[:140], embs=embs[:140])
        preds = router.predict_quality(x[140:], embs=embs[140:])
        chosen = select_strategy_with_penalty(preds, [10.0, 45.0, 55.0, 120.0], latency_lambda=0.0)
        res = evaluate_routing_choices(chosen, y[140:], [10.0, 45.0, 55.0, 120.0], best_single_idx=2)
        assert res["ndcg@10"] > res["best_single_ndcg@10"] + 0.15

        # High latency penalty should push choices toward cheap strategy 0
        chosen_cheap = select_strategy_with_penalty(preds, [10.0, 45.0, 55.0, 120.0], latency_lambda=1.0)
        assert float(np.mean(chosen_cheap == 0)) > 0.85

    mlp = MLPUtilityRouter(hidden_dim=32, epochs=15, seed=42).fit(x[:140], embs[:140], y[:140])
    mlp_preds = mlp.predict_quality(x[140:], embs[140:])
    assert mlp_preds.shape == (60, 4)
