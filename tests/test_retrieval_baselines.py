"""Unit tests for Phase 3 retrieval baselines: BM25 parity, TF-IDF, dense exact & FAISS."""

from __future__ import annotations

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from ragarena.retrieval.bm25 import BM25Retriever, tokenize_text
from ragarena.retrieval.dense import exact_cosine_topk
from ragarena.retrieval.tfidf import TfidfRetriever

SAMPLE_CORPUS = {
    "d1": "Aspirin reduces platelet aggregation and lowers myocardial infarction risk.",
    "d2": "Compound interest grows retirement savings over long investment horizons.",
    "d3": "Transformer attention mechanisms replace recurrent neural networks in NLP.",
    "d4": "Low dose aspirin therapy helps prevent stroke in high risk cardiac patients.",
    "d5": "Index funds provide low fee diversified exposure to equity markets.",
}


def test_bm25_exact_parity_with_rank_bm25() -> None:
    doc_ids = list(SAMPLE_CORPUS.keys())
    tokenized = [tokenize_text(SAMPLE_CORPUS[d]) for d in doc_ids]

    ref = BM25Okapi(tokenized, k1=1.5, b=0.75)
    ours = BM25Retriever(k1=1.5, b=0.75, idf_mode="okapi", epsilon=0.25).fit(SAMPLE_CORPUS)

    for query in [
        "aspirin myocardial infarction risk",
        "low fee index funds investment",
        "transformer attention nlp",
        "unknownwordxyz",
    ]:
        ref_scores = np.asarray(ref.get_scores(tokenize_text(query)), dtype=np.float64)
        our_scores = ours.score_all(query)
        assert np.allclose(our_scores, ref_scores, atol=1e-6), (
            f"BM25 parity failed on '{query}': max diff = {np.max(np.abs(our_scores - ref_scores))}"
        )


def test_bm25_lucene_and_set_params() -> None:
    bm25 = BM25Retriever(k1=1.2, b=0.75, idf_mode="lucene", remove_stopwords=True).fit(SAMPLE_CORPUS)
    run, timing = bm25.search_batch({"q1": "aspirin prevents stroke"}, top_k=3)
    top_docs = list(run["q1"].keys())
    assert top_docs[0] in ("d1", "d4")
    assert set(top_docs[:2]) == {"d1", "d4"}
    assert timing.index_size_mb > 0.0

    # Updating k1/b dynamically changes scores cleanly
    s1 = bm25.score_all("aspirin risk").copy()
    bm25.set_params(k1=0.6, b=0.3)
    s2 = bm25.score_all("aspirin risk")
    assert not np.allclose(s1, s2)


def test_tfidf_retriever() -> None:
    tfidf = TfidfRetriever().fit(SAMPLE_CORPUS)
    run, timing = tfidf.search_batch({"q1": "diversified index funds equity"}, top_k=3)
    assert list(run["q1"].keys())[0] == "d5"
    assert timing.latency_p50_ms >= 0.0


def test_exact_cosine_topk() -> None:
    rng = np.random.default_rng(42)
    doc_embs = rng.normal(size=(200, 32)).astype(np.float32)
    doc_embs /= np.linalg.norm(doc_embs, axis=1, keepdims=True)
    q_embs = doc_embs[:5].copy()
    doc_ids = [f"doc_{i}" for i in range(200)]

    res, lats = exact_cosine_topk(q_embs, doc_embs, doc_ids, top_k=5)
    assert len(res) == 5
    assert len(lats) == 5
    for i in range(5):
        assert list(res[i].keys())[0] == f"doc_{i}"
        assert list(res[i].values())[0] == pytest.approx(1.0, abs=1e-5)
