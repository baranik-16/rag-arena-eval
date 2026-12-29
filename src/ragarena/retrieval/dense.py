"""Dense bi-encoder retriever with GPU batching, disk embedding cache, exact & FAISS search."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/processed/hf_cache").resolve()))

import numpy as np
import torch

from ragarena.retrieval.bm25 import RetrievalTiming


@dataclass(frozen=True)
class DenseModelSpec:
    """Bi-encoder model configuration including required query/passage prompt prefixes."""

    key: str
    model_name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_seq_length: int = 512


DEFAULT_DENSE_MODELS: dict[str, DenseModelSpec] = {
    "dense_minilm": DenseModelSpec(
        key="dense_minilm",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        query_prefix="",
        passage_prefix="",
        max_seq_length=256,
    ),
    "dense_bge_small": DenseModelSpec(
        key="dense_bge_small",
        model_name="BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        max_seq_length=512,
    ),
    "dense_e5_small": DenseModelSpec(
        key="dense_e5_small",
        model_name="intfloat/e5-small-v2",
        query_prefix="query: ",
        passage_prefix="passage: ",
        max_seq_length=512,
    ),
    "dense_gte_small": DenseModelSpec(
        key="dense_gte_small",
        model_name="thenlper/gte-small",
        query_prefix="",
        passage_prefix="",
        max_seq_length=512,
    ),
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")


def exact_cosine_topk(
    query_embs: np.ndarray,
    doc_embs: np.ndarray,
    doc_ids: Sequence[str],
    top_k: int = 100,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Exact inner-product top-k search over L2-normalized float32 embeddings."""
    n_docs = len(doc_ids)
    k = min(top_k, n_docs)
    results: list[dict[str, float]] = []
    latencies_ms = np.zeros(len(query_embs), dtype=np.float64)

    for qi in range(len(query_embs)):
        t0 = time.perf_counter()
        scores = doc_embs @ query_embs[qi]
        idx = np.argpartition(scores, -k)[-k:] if k < n_docs else np.arange(n_docs)
        pairs = [(doc_ids[i], float(scores[i])) for i in idx]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        results.append(dict(pairs[:k]))
        latencies_ms[qi] = (time.perf_counter() - t0) * 1000.0

    return results, latencies_ms


class DenseRetriever:
    """Dense bi-encoder retriever with persistent disk embedding cache."""

    def __init__(
        self,
        spec: DenseModelSpec,
        *,
        cache_dir: Path = Path("data/processed/embeddings"),
        batch_size: int = 128,
        device: str | None = None,
    ) -> None:
        self.spec = spec
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self.doc_ids: list[str] = []
        self.doc_embs: np.ndarray | None = None
        self.build_time_s: float = 0.0

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(
                    self.spec.model_name, device=self.device, local_files_only=True
                )
            except Exception:  # noqa: BLE001
                model = SentenceTransformer(self.spec.model_name, device=self.device)
            model.max_seq_length = self.spec.max_seq_length
            if self.device == "cuda":
                model.half()
            self._model = model
        return self._model

    def encode_texts(self, texts: Sequence[str], *, is_query: bool) -> np.ndarray:
        """Encode texts into L2-normalized float32 vectors."""
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        model = self._get_model()
        embs = model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=len(prefixed) > 1000,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embs, dtype=np.float32)

    def fit(
        self,
        corpus: Mapping[str, str] | Sequence[tuple[str, str]],
        *,
        cache_tag: str | None = None,
    ) -> DenseRetriever:
        """Encode (or load from disk cache) all corpus documents."""
        items = list(corpus.items()) if isinstance(corpus, Mapping) else list(corpus)
        self.doc_ids = [did for did, _ in items]

        emb_path: Path | None = None
        meta_path: Path | None = None
        if cache_tag is not None:
            folder = self.cache_dir / _slug(cache_tag)
            folder.mkdir(parents=True, exist_ok=True)
            slug = _slug(self.spec.key)
            emb_path = folder / f"{slug}.npy"
            meta_path = folder / f"{slug}_meta.json"

            if emb_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("doc_ids") == self.doc_ids and meta.get("model") == self.spec.model_name:
                    self.doc_embs = np.load(emb_path)
                    self.build_time_s = float(meta.get("build_time_s", 0.0))
                    return self

        t0 = time.perf_counter()
        texts = [txt for _, txt in items]
        self.doc_embs = self.encode_texts(texts, is_query=False)
        self.build_time_s = time.perf_counter() - t0

        if emb_path is not None and meta_path is not None:
            np.save(emb_path, self.doc_embs)
            meta_path.write_text(
                json.dumps(
                    {
                        "model": self.spec.model_name,
                        "key": self.spec.key,
                        "build_time_s": round(self.build_time_s, 4),
                        "n_docs": len(self.doc_ids),
                        "dim": int(self.doc_embs.shape[1]),
                        "doc_ids": self.doc_ids,
                    }
                ),
                encoding="utf-8",
            )
        return self

    def index_size_mb(self) -> float:
        if self.doc_embs is None:
            return 0.0
        return self.doc_embs.nbytes / (1024.0 * 1024.0)

    def search_batch(
        self,
        queries: Mapping[str, str],
        *,
        top_k: int = 100,
        measure_single_query_latency: bool = True,
    ) -> tuple[dict[str, dict[str, float]], RetrievalTiming]:
        """Encode queries and run exact top-k inner-product search."""
        assert self.doc_embs is not None, "Call fit() before search_batch()."
        qids = list(queries.keys())
        qtexts = [queries[q] for q in qids]

        # Measure realistic end-to-end single-query latency (encode + search) on a sample
        sample_latencies_ms: list[float] = []
        if measure_single_query_latency and qtexts:
            # Warmup 3 queries
            for qt in qtexts[:3]:
                _ = self.encode_texts([qt], is_query=True)
            n_probe = min(50, len(qtexts))
            for qt in qtexts[:n_probe]:
                t0 = time.perf_counter()
                qe = self.encode_texts([qt], is_query=True)[0]
                scores = self.doc_embs @ qe
                k = min(top_k, len(self.doc_ids))
                _ = np.argpartition(scores, -k)[-k:]
                sample_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Batched encoding for full evaluation speed
        q_embs = self.encode_texts(qtexts, is_query=True)
        ranked_list, search_lat = exact_cosine_topk(q_embs, self.doc_embs, self.doc_ids, top_k=top_k)
        run = dict(zip(qids, ranked_list, strict=True))

        lat = (
            np.asarray(sample_latencies_ms, dtype=np.float64)
            if sample_latencies_ms
            else search_lat
        )
        timing = RetrievalTiming(
            index_build_s=round(self.build_time_s, 4),
            index_size_mb=round(self.index_size_mb(), 3),
            latency_p50_ms=round(float(np.percentile(lat, 50)), 3),
            latency_p95_ms=round(float(np.percentile(lat, 95)), 3),
            latency_mean_ms=round(float(lat.mean()), 3),
        )
        return run, timing

    def release_gpu(self) -> None:
        """Free GPU memory between models."""
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
