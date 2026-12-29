"""Sublinear TF-IDF cosine retriever built on sparse CSR matrix operations."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from ragarena.retrieval.bm25 import RetrievalTiming


class TfidfRetriever:
    """Sparse TF-IDF cosine similarity baseline."""

    def __init__(
        self,
        *,
        sublinear_tf: bool = True,
        ngram_range: tuple[int, int] = (1, 1),
        max_features: int | None = None,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=sublinear_tf,
            ngram_range=ngram_range,
            max_features=max_features,
            token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
            norm="l2",
        )
        self.doc_ids: list[str] = []
        self.doc_matrix: csr_matrix | None = None
        self.build_time_s: float = 0.0

    def fit(self, corpus: Mapping[str, str] | Sequence[tuple[str, str]]) -> TfidfRetriever:
        t0 = time.perf_counter()
        items = list(corpus.items()) if isinstance(corpus, Mapping) else list(corpus)
        self.doc_ids = [did for did, _ in items]
        texts = [txt for _, txt in items]
        self.doc_matrix = self.vectorizer.fit_transform(texts).tocsr()
        self.build_time_s = time.perf_counter() - t0
        return self

    def index_size_mb(self) -> float:
        if self.doc_matrix is None:
            return 0.0
        nbytes = (
            self.doc_matrix.data.nbytes
            + self.doc_matrix.indices.nbytes
            + self.doc_matrix.indptr.nbytes
        )
        return nbytes / (1024.0 * 1024.0)

    def search_batch(
        self,
        queries: Mapping[str, str],
        top_k: int = 100,
    ) -> tuple[dict[str, dict[str, float]], RetrievalTiming]:
        assert self.doc_matrix is not None, "Call fit() before search_batch()."
        run: dict[str, dict[str, float]] = {}
        latencies_ms: list[float] = []
        n_docs = len(self.doc_ids)
        k = min(top_k, n_docs)

        for qid, qtext in queries.items():
            t0 = time.perf_counter()
            q_vec = self.vectorizer.transform([qtext])
            scores = (self.doc_matrix @ q_vec.T).toarray().ravel()
            top_idx = np.argpartition(scores, -k)[-k:] if k < n_docs else np.arange(n_docs)
            pairs = [(self.doc_ids[i], float(scores[i])) for i in top_idx if scores[i] > 0.0]
            pairs.sort(key=lambda kv: (-kv[1], kv[0]))
            run[qid] = dict(pairs[:k])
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
