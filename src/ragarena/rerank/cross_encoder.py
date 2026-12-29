"""Cross-encoder neural reranker with GPU FP16 batching and single-query latency probing."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/processed/hf_cache").resolve()))

import numpy as np
import torch

from ragarena.evaluation.retrieval_metrics import sort_run_scores


@dataclass
class RerankTiming:
    rerank_p50_ms: float
    rerank_p95_ms: float
    rerank_mean_ms: float


class CrossEncoderReranker:
    """Reranks top-M candidates from a first-stage retriever using a Hugging Face CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        max_length: int = 512,
        max_doc_chars: int = 1800,
        batch_size: int = 128,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.max_doc_chars = max_doc_chars
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            try:
                model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:  # noqa: BLE001
                model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                )
            if self.device == "cuda":
                model.model.half()
            self._model = model
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=np.float32)
        model = self._get_model()
        scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(scores, dtype=np.float32).ravel()

    def rerank_run(
        self,
        queries: Mapping[str, str],
        corpus: Mapping[str, str],
        first_stage_run: Mapping[str, Mapping[str, float]],
        *,
        rerank_depth: int = 50,
        top_k: int = 100,
        measure_latency: bool = True,
    ) -> tuple[dict[str, dict[str, float]], RerankTiming]:
        """Rerank the top ``rerank_depth`` docs per query while preserving tail ordering."""
        qids = list(queries.keys())

        # Realistic single-query latency probe on up to 35 queries
        probe_ms: list[float] = []
        if measure_latency and qids:
            # Warmup
            warm_q = qids[0]
            warm_docs = sort_run_scores(first_stage_run.get(warm_q, {}))[: min(10, rerank_depth)]
            if warm_docs:
                self.score_pairs(
                    [(queries[warm_q], corpus.get(d, "")[: self.max_doc_chars]) for d in warm_docs]
                )
            for qid in qids[: min(35, len(qids))]:
                cands = sort_run_scores(first_stage_run.get(qid, {}))[:rerank_depth]
                if not cands:
                    continue
                pairs = [(queries[qid], corpus.get(d, "")[: self.max_doc_chars]) for d in cands]
                t0 = time.perf_counter()
                _ = self.score_pairs(pairs)
                probe_ms.append((time.perf_counter() - t0) * 1000.0)

        # Batched scoring across all queries for fast evaluation
        all_pairs: list[tuple[str, str]] = []
        slices: list[tuple[str, list[str], list[str]]] = []

        for qid in qids:
            ranked = sort_run_scores(first_stage_run.get(qid, {}))
            head = ranked[:rerank_depth]
            tail = ranked[rerank_depth:top_k]
            qtext = queries[qid]
            for d in head:
                all_pairs.append((qtext, corpus.get(d, "")[: self.max_doc_chars]))
            slices.append((qid, head, tail))

        all_scores = self.score_pairs(all_pairs)

        reranked: dict[str, dict[str, float]] = {}
        offset = 0
        for qid, head, tail in slices:
            n_h = len(head)
            if n_h == 0:
                reranked[qid] = {}
                continue
            q_scores = all_scores[offset : offset + n_h]
            offset += n_h
            head_pairs = [(d, float(s)) for d, s in zip(head, q_scores, strict=True)]
            head_pairs.sort(key=lambda kv: (-kv[1], kv[0]))
            min_head = head_pairs[-1][1]
            # Preserve tail strictly below min reranked score
            tail_pairs = [(d, min_head - 1.0 - idx * 1e-4) for idx, d in enumerate(tail)]
            reranked[qid] = dict((head_pairs + tail_pairs)[:top_k])

        lat = np.asarray(probe_ms, dtype=np.float64) if probe_ms else np.zeros(1)
        timing = RerankTiming(
            rerank_p50_ms=round(float(np.percentile(lat, 50)), 3),
            rerank_p95_ms=round(float(np.percentile(lat, 95)), 3),
            rerank_mean_ms=round(float(lat.mean()), 3),
        )
        return reranked, timing

    def release_gpu(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
