"""Unit tests for Phase 4 fusion, reranking, and query transformation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragarena.fusion.fusion import reciprocal_rank_fusion, weighted_score_fusion
from ragarena.llm.provider import CachedLLMClient, NullLLMProvider
from ragarena.retrieval.bm25 import BM25Retriever
from ragarena.retrieval.query_transform import (
    generate_hyde_document,
    generate_multi_queries,
    multi_query_rrf_bm25,
    rm3_expand_query,
    rm3_search_batch,
)


def test_rrf_hand_computed() -> None:
    run_a = {"q1": {"d1": 10.0, "d2": 5.0}}  # d1 rank 1, d2 rank 2
    run_b = {"q1": {"d2": 0.9, "d3": 0.8}}   # d2 rank 1, d3 rank 2
    fused, _ = reciprocal_rank_fusion([run_a, run_b], k=60, top_k=10)
    # d2 appears in both (1/62 + 1/61) -> should be #1
    assert list(fused["q1"].keys())[0] == "d2"
    assert fused["q1"]["d2"] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused["q1"]["d1"] == pytest.approx(1.0 / 61)
    assert fused["q1"]["d3"] == pytest.approx(1.0 / 62)


def test_weighted_fusion_minmax_and_zscore() -> None:
    run_a = {"q1": {"d1": 100.0, "d2": 50.0, "d3": 0.0}}
    run_b = {"q1": {"d1": 0.2, "d2": 0.8, "d3": 0.5}}

    f_mm, _ = weighted_score_fusion(run_a, run_b, alpha=0.5, norm="minmax")
    # d1: 0.5*1.0 + 0.5*0.0 = 0.5; d2: 0.5*0.5 + 0.5*1.0 = 0.75; d3: 0.5*0.0 + 0.5*0.5 = 0.25
    assert list(f_mm["q1"].keys()) == ["d2", "d1", "d3"]
    assert f_mm["q1"]["d2"] == pytest.approx(0.75)

    f_zs, _ = weighted_score_fusion(run_a, run_b, alpha=0.5, norm="zscore")
    assert list(f_zs["q1"].keys())[0] == "d2"


def test_rm3_and_llm_query_transform(tmp_path: Path) -> None:
    corpus = {
        "d1": "Aspirin reduces platelet aggregation and lowers heart attack risk in clinical trials.",
        "d2": "Platelet aggregation inhibitors like clopidogrel prevent thrombosis and stroke.",
        "d3": "Compound interest grows retirement portfolios over decades.",
    }
    bm25 = BM25Retriever().fit(corpus)
    expanded = rm3_expand_query("aspirin heart attack", bm25, corpus, fb_docs=2, fb_terms=8)
    assert "platelet" in expanded.lower() or "clinical" in expanded.lower()
    assert len(expanded.split()) > 6

    run, timing = rm3_search_batch({"q1": "aspirin heart attack"}, bm25, corpus)
    assert list(run["q1"].keys())[0] == "d1"
    assert timing.latency_p50_ms >= 0.0

    # LLM multi-query + HyDE with offline mock provider
    provider = NullLLMProvider(fixed_response="platelet inhibitor therapy\nmyocardial infarction aspirin")
    client = CachedLLMClient(provider, cache_dir=tmp_path / "cache", requests_per_minute=0)
    variants = generate_multi_queries("aspirin heart", client, n_variants=2)
    assert len(variants) == 3
    hyde = generate_hyde_document("aspirin heart", client)
    assert len(hyde) > 0
    mq_run = multi_query_rrf_bm25({"q1": "aspirin heart"}, bm25, client, n_variants=2)
    assert "d1" in mq_run["q1"]
