"""From-scratch Okapi/Lucene BM25 retriever with inverted index and rank_bm25 parity."""

from __future__ import annotations

import math
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize_text(
    text: str,
    *,
    remove_stopwords: bool = False,
    min_len: int = 1,
) -> list[str]:
    """Fast alphanumeric lowercase tokenizer with optional stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS and len(t) >= min_len]
    elif min_len > 1:
        tokens = [t for t in tokens if len(t) >= min_len]
    return tokens


@dataclass
class RetrievalTiming:
    """Timing and index footprint statistics for a retrieval run."""

    index_build_s: float
    index_size_mb: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float


class BM25Retriever:
    """From-scratch inverted-index BM25 retriever supporting Okapi and Lucene IDF modes.

    When ``idf_mode='okapi'`` and ``epsilon=0.25`` with matching tokenization, scores
    match ``rank_bm25.BM25Okapi`` to floating-point precision (<= 1e-6).
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        idf_mode: Literal["okapi", "lucene"] = "lucene",
        epsilon: float = 0.25,
        remove_stopwords: bool = False,
        tokenizer: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.idf_mode = idf_mode
        self.epsilon = float(epsilon)
        self.remove_stopwords = remove_stopwords
        self._tokenizer = tokenizer

        self.doc_ids: list[str] = []
        self.doc_len: np.ndarray = np.empty(0, dtype=np.float64)
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.postings_docs: dict[str, np.ndarray] = {}
        self.postings_tfs: dict[str, np.ndarray] = {}
        self.build_time_s: float = 0.0

    def _tokenize(self, text: str) -> list[str]:
        if self._tokenizer is not None:
            return self._tokenizer(text)
        return tokenize_text(text, remove_stopwords=self.remove_stopwords)

    def fit(self, corpus: Mapping[str, str] | Sequence[tuple[str, str]]) -> BM25Retriever:
        """Build inverted index and IDF table over (doc_id, text) pairs."""
        t0 = time.perf_counter()
        items = list(corpus.items()) if isinstance(corpus, Mapping) else list(corpus)
        n_docs = len(items)
        self.doc_ids = [doc_id for doc_id, _ in items]
        lengths = np.zeros(n_docs, dtype=np.float64)

        raw_docs: dict[str, list[int]] = defaultdict(list)
        raw_tfs: dict[str, list[int]] = defaultdict(list)

        for idx, (_, text) in enumerate(items):
            tokens = self._tokenize(text)
            lengths[idx] = len(tokens)
            counts = Counter(tokens)
            for term, tf in counts.items():
                raw_docs[term].append(idx)
                raw_tfs[term].append(tf)

        self.doc_len = lengths
        self.avgdl = float(lengths.mean()) if n_docs > 0 else 1.0
        if self.avgdl == 0.0:
            self.avgdl = 1.0

        self.postings_docs = {t: np.asarray(d, dtype=np.int32) for t, d in raw_docs.items()}
        self.postings_tfs = {t: np.asarray(f, dtype=np.float64) for t, f in raw_tfs.items()}

        # Compute IDF table
        idf: dict[str, float] = {}
        if self.idf_mode == "okapi":
            idf_sum = 0.0
            negative_terms: list[str] = []
            for term, d_arr in self.postings_docs.items():
                df = len(d_arr)
                val = math.log(n_docs - df + 0.5) - math.log(df + 0.5)
                idf[term] = val
                idf_sum += val
                if val < 0.0:
                    negative_terms.append(term)
            avg_idf = idf_sum / max(1, len(idf))
            floor_val = self.epsilon * avg_idf
            for term in negative_terms:
                idf[term] = floor_val
        else:
            # Lucene BM25 IDF: strictly non-negative ln(1 + (N - df + 0.5) / (df + 0.5))
            for term, d_arr in self.postings_docs.items():
                df = len(d_arr)
                idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        self.idf = idf
        self.build_time_s = time.perf_counter() - t0
        return self

    def set_params(self, k1: float, b: float) -> BM25Retriever:
        """Update (k1, b) without rebuilding the inverted index (fast for dev tuning)."""
        self.k1 = float(k1)
        self.b = float(b)
        return self

    def index_size_mb(self) -> float:
        """Estimate in-memory inverted index size in megabytes."""
        total_bytes = self.doc_len.nbytes
        for arr in self.postings_docs.values():
            total_bytes += arr.nbytes
        for arr in self.postings_tfs.values():
            total_bytes += arr.nbytes
        total_bytes += sum(sys.getsizeof(k) for k in self.idf)
        return total_bytes / (1024.0 * 1024.0)

    def score_all(self, query: str) -> np.ndarray:
        """Return exact BM25 score vector aligned with self.doc_ids."""
        n_docs = len(self.doc_ids)
        scores = np.zeros(n_docs, dtype=np.float64)
        q_tokens = self._tokenize(query)
        if not q_tokens or n_docs == 0:
            return scores

        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        # Note: rank_bm25 adds per query token occurrence (duplicates weight linearly)
        for term in q_tokens:
            post_docs = self.postings_docs.get(term)
            if post_docs is None:
                continue
            tf = self.postings_tfs[term]
            dl = self.doc_len[post_docs]
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            scores[post_docs] += self.idf[term] * (tf * (k1 + 1.0)) / denom
        return scores

    def search_one(self, query: str, top_k: int = 100) -> dict[str, float]:
        """Return top-k {doc_id: score} sorted descending."""
        scores = self.score_all(query)
        n = len(scores)
        if n == 0:
            return {}
        k = min(top_k, n)
        top_idx = np.argpartition(scores, -k)[-k:] if k < n else np.arange(n)
        # Filter zero-score non-matches unless needed, sort deterministically
        pairs = [(self.doc_ids[i], float(scores[i])) for i in top_idx if scores[i] > 0.0]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        return dict(pairs[:k])

    def search_batch(
        self,
        queries: Mapping[str, str],
        top_k: int = 100,
    ) -> tuple[dict[str, dict[str, float]], RetrievalTiming]:
        """Search a mapping of {qid: query_text} and measure per-query latencies."""
        run: dict[str, dict[str, float]] = {}
        latencies_ms: list[float] = []
        for qid, qtext in queries.items():
            t0 = time.perf_counter()
            run[qid] = self.search_one(qtext, top_k=top_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
        timing = RetrievalTiming(
            index_build_s=round(self.build_time_s, 4),
            index_size_mb=round(self.index_size_mb(), 3),
            latency_p50_ms=round(float(np.percentile(lat, 50)), 3),
            latency_p95_ms=round(float(np.percentile(lat, 95)), 3),
            latency_mean_ms=round(float(lat.mean()), 3),
        )
        return run, timing
