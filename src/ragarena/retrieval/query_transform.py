"""Query transformations: offline RM3 pseudo-relevance feedback + optional cached LLM Multi-Query/HyDE."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping

import numpy as np

from ragarena.evaluation.retrieval_metrics import sort_run_scores
from ragarena.fusion.fusion import reciprocal_rank_fusion
from ragarena.llm.provider import CachedLLMClient
from ragarena.retrieval.bm25 import BM25Retriever, RetrievalTiming, tokenize_text


def rm3_expand_query(
    query: str,
    bm25: BM25Retriever,
    corpus: Mapping[str, str],
    *,
    fb_docs: int = 3,
    fb_terms: int = 6,
) -> str:
    """Offline RM3-inspired pseudo-relevance feedback lexical query expansion."""
    initial = bm25.search_one(query, top_k=fb_docs)
    if not initial:
        return query
    orig_tokens = tokenize_text(query, remove_stopwords=True)
    orig_set = set(orig_tokens)

    term_weights: Counter[str] = Counter()
    scores = np.array(list(initial.values()), dtype=np.float64)
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()

    for (doc_id, _), p_doc in zip(initial.items(), probs, strict=True):
        tokens = tokenize_text(corpus.get(doc_id, ""), remove_stopwords=True, min_len=3)
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        for term, cnt in tf.items():
            if term in orig_set:
                continue
            idf = bm25.idf.get(term, 0.0)
            term_weights[term] += float(p_doc) * (cnt / dl) * idf

    exp_terms = [t for t, _ in term_weights.most_common(fb_terms)]
    if not exp_terms:
        return query
    # Repeat original query twice to keep ~0.65 interpolation weight on original terms
    return f"{query} {query} {' '.join(exp_terms)}"


def rm3_search_batch(
    queries: Mapping[str, str],
    bm25: BM25Retriever,
    corpus: Mapping[str, str],
    *,
    fb_docs: int = 3,
    fb_terms: int = 6,
    top_k: int = 100,
) -> tuple[dict[str, dict[str, float]], RetrievalTiming]:
    """Run two-pass BM25 + RM3 pseudo-relevance feedback across a query batch."""
    run: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []

    for qid, qtext in queries.items():
        t0 = time.perf_counter()
        expanded = rm3_expand_query(qtext, bm25, corpus, fb_docs=fb_docs, fb_terms=fb_terms)
        run[qid] = bm25.search_one(expanded, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    timing = RetrievalTiming(
        index_build_s=round(bm25.build_time_s, 4),
        index_size_mb=round(bm25.index_size_mb(), 3),
        latency_p50_ms=round(float(np.percentile(lat, 50)), 3),
        latency_p95_ms=round(float(np.percentile(lat, 95)), 3),
        latency_mean_ms=round(float(lat.mean()), 3),
    )
    return run, timing


def generate_multi_queries(
    query: str,
    llm_client: CachedLLMClient,
    *,
    n_variants: int = 3,
) -> list[str]:
    """Generate alternative search query formulations using a cached LLM provider."""
    prompt = (
        f"Rewrite the following search query into {n_variants} diverse, concise search queries "
        f"that capture synonyms and related terminology. Return one query per line, no numbering.\n\n"
        f"Query: {query}"
    )
    resp = llm_client.generate(prompt, temperature=0.0, max_output_tokens=160)
    lines = [ln.strip("-•0123456789. \t") for ln in resp.text.splitlines() if ln.strip()]
    variants = [query] + [ln for ln in lines if ln][:n_variants]
    return list(dict.fromkeys(variants))


def generate_hyde_document(
    query: str,
    llm_client: CachedLLMClient,
) -> str:
    """Generate a hypothetical answer passage (HyDE; Gao et al., 2023) via cached LLM."""
    prompt = (
        "Write a concise, factual single-paragraph passage (3-4 sentences) that would directly "
        "answer the following question.\n\n"
        f"Question: {query}\n\nPassage:"
    )
    resp = llm_client.generate(prompt, temperature=0.0, max_output_tokens=180)
    return resp.text.strip() or query


def multi_query_rrf_bm25(
    queries: Mapping[str, str],
    bm25: BM25Retriever,
    llm_client: CachedLLMClient,
    *,
    n_variants: int = 3,
    top_k: int = 100,
) -> dict[str, dict[str, float]]:
    """Run BM25 for each LLM-generated query variant and fuse via RRF."""
    out: dict[str, dict[str, float]] = {}
    for qid, qtext in queries.items():
        variants = generate_multi_queries(qtext, llm_client, n_variants=n_variants)
        sub_runs = [{qid: bm25.search_one(v, top_k=top_k)} for v in variants]
        fused, _ = reciprocal_rank_fusion(sub_runs, k=60, top_k=top_k)
        # Keep deterministic rank ordering
        ranked = sort_run_scores(fused.get(qid, {}))
        out[qid] = {d: fused[qid][d] for d in ranked}
    return out
