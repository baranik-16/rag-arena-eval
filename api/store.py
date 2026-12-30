"""Cached artifact store, live router inference, and optional local live retrieval."""

from __future__ import annotations

import gzip
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ragarena.router.router import (
    STRATEGY_LABELS,
    TEXT_FEATURE_NAMES,
    extract_text_features,
)

STRATEGY_FAMILIES: dict[str, str] = {
    "bm25_default": "lexical",
    "dense_bge_small": "dense",
    "hybrid_zscore_bge": "hybrid",
    "hybrid_rrf_bge_rerank": "reranked",
}

ARTIFACTS_DIR = Path("artifacts")
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

VALID_DATASETS = ("scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper")
PERMISSIVE_DATASETS = {"hotpotqa", "qasper"}


def _read_artifact(rel_path: str) -> Any:
    path = ARTIFACTS_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Missing demo pack artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class ArtifactStore:
    """In-memory cached store over /artifacts with optional local live capabilities."""

    def __init__(
        self,
        artifacts_dir: Path = ARTIFACTS_DIR,
        raw_dir: Path = RAW_DATA_DIR,
        processed_dir: Path = PROCESSED_DIR,
        force_demo_pack: bool = False,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.force_demo_pack = force_demo_pack or os.environ.get("RAGARENA_DEMO_PACK", "") == "1"
        self._json_cache: dict[str, Any] = {}
        self._router_bundle: dict[str, Any] | None = None
        self._live_bm25_cache: dict[str, tuple[Any, Any]] = {}
        self._raw_bundle_cache: dict[str, Any] = {}

    def load_json(self, rel_path: str) -> Any:
        if rel_path not in self._json_cache:
            path = self.artifacts_dir / rel_path
            gz_path = self.artifacts_dir / f"{rel_path}.gz"
            if path.exists():
                self._json_cache[rel_path] = json.loads(path.read_text(encoding="utf-8"))
            elif gz_path.exists():
                with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                    self._json_cache[rel_path] = json.load(fh)
            else:
                raise FileNotFoundError(f"Missing artifact: {path} (or {gz_path})")
        return self._json_cache[rel_path]

    @property
    def local_raw_available(self) -> bool:
        if self.force_demo_pack:
            return False
        return (self.raw_dir / "scifact").exists() or (self.raw_dir / "hotpotqa").exists()

    @property
    def local_indexes_available(self) -> bool:
        if self.force_demo_pack:
            return False
        return self.local_raw_available and (self.processed_dir / "embeddings").exists()

    def get_router_bundle(self) -> dict[str, Any] | None:
        if self._router_bundle is None:
            model_path = self.artifacts_dir / "router_model.joblib"
            if model_path.exists():
                self._router_bundle = joblib.load(model_path)
        return self._router_bundle

    def predict_route(self, query: str, latency_penalty: float = 0.015) -> dict[str, Any]:
        """Run real inference with the committed text-only LightGBM router artifact."""
        t0 = time.perf_counter()
        bundle = self.get_router_bundle()
        if bundle is None:
            raise RuntimeError("Router model artifact (artifacts/router_model.joblib) not found.")

        router = bundle["router"]
        strategies: list[str] = list(bundle["strategies"])
        latencies = np.asarray(bundle["strategy_latencies_ms"], dtype=np.float64)

        feats = extract_text_features(query)
        x = feats.reshape(1, -1)
        preds = np.clip(router.predict_quality(x, embs=None), 0.0, 1.0)[0]

        lat_norm = latencies / float(np.max(latencies))
        utilities = preds - latency_penalty * lat_norm
        chosen_idx = int(np.argmax(utilities))
        chosen = strategies[chosen_idx]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "recommended_strategy": chosen,
            "recommended_label": STRATEGY_LABELS.get(chosen, chosen),
            "recommended_family": STRATEGY_FAMILIES.get(chosen, "hybrid"),
            "predicted_ndcg10": {s: round(float(preds[i]), 4) for i, s in enumerate(strategies)},
            "utility_scores": {s: round(float(utilities[i]), 4) for i, s in enumerate(strategies)},
            "expected_latency_ms": round(float(latencies[chosen_idx]), 1),
            "latency_penalty": float(latency_penalty),
            "features": {name: round(float(feats[i]), 4) for i, name in enumerate(TEXT_FEATURE_NAMES)},
            "inference_ms": round(elapsed_ms, 2),
        }

    def _get_raw_bundle(self, dataset: str) -> Any | None:
        if self.force_demo_pack or not self.local_raw_available:
            return None
        if dataset not in self._raw_bundle_cache:
            try:
                from ragarena.data.loaders import load_dataset

                self._raw_bundle_cache[dataset] = load_dataset(dataset)
            except Exception:
                return None
        return self._raw_bundle_cache[dataset]

    def hydrate_query_record(self, dataset: str, rec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Hydrate text locally for non-redistributable datasets only if data/raw exists."""
        if rec.get("text_redistributable") or self.force_demo_pack:
            return rec, False
        # Avoid loading huge corpora on list requests; hydrate only if raw bundle already loaded
        bundle = self._raw_bundle_cache.get(dataset)
        if bundle is None:
            return rec, False
        qid = rec["query_id"]
        q = bundle.queries["test"].get(qid)
        if q is None:
            return rec, False
        out = dict(rec)
        out["query_text"] = q.text
        out["query_label"] = q.text
        return out, True

    def run_live_retrieve(
        self,
        *,
        dataset: str,
        query: str,
        strategy: str = "bm25_default",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Execute live retrieval when local raw data + indexes exist; else return demo-pack message."""
        if self.force_demo_pack or not self.local_raw_available:
            return {
                "available": False,
                "mode": "demo_pack",
                "message": (
                    "Live retrieval requires local raw corpora and processed indexes in data/raw/ "
                    "and data/processed/. Running in self-contained Demo Pack mode — browse "
                    "precomputed results across 3,643 real test queries or run scripts/download_data.py locally."
                ),
                "dataset": dataset,
                "strategy": strategy,
                "query": query,
                "stage_latencies_ms": {},
                "total_latency_ms": 0.0,
                "hits": [],
            }

        t_total = time.perf_counter()
        stage_ms: dict[str, float] = {}

        bundle = self._get_raw_bundle(dataset)
        if bundle is None:
            return {
                "available": False,
                "mode": "demo_pack",
                "message": f"Dataset '{dataset}' is not present locally in data/raw/.",
                "dataset": dataset,
                "strategy": strategy,
                "query": query,
                "stage_latencies_ms": {},
                "total_latency_ms": 0.0,
                "hits": [],
            }

        # Lazy-build BM25 index in memory for fast live queries
        t0 = time.perf_counter()
        if dataset not in self._live_bm25_cache:
            from ragarena.retrieval.bm25 import BM25Index

            doc_ids = list(bundle.corpus.keys())
            doc_texts = [bundle.corpus[d].full_text for d in doc_ids]
            idx = BM25Index.build(doc_ids, doc_texts)
            self._live_bm25_cache[dataset] = (idx, doc_ids)
        bm25_idx, _ = self._live_bm25_cache[dataset]
        stage_ms["index_ready_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        bm25_scores = bm25_idx.score_query(query, top_k=max(50, top_k))
        stage_ms["bm25_retrieval_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        final_scores = bm25_scores

        # Optional dense / hybrid path if precomputed BGE corpus embeddings exist locally
        if strategy in ("dense_bge_small", "hybrid_zscore_bge"):
            emb_path = self.processed_dir / "embeddings" / dataset / "dense_bge_small.npy"
            meta_path = self.processed_dir / "embeddings" / dataset / "dense_bge_small_meta.json"
            if emb_path.exists() and meta_path.exists():
                t2 = time.perf_counter()
                os.environ.setdefault("HF_HOME", str((self.processed_dir / "hf_cache").resolve()))
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                from ragarena.fusion.fusion import zscore_fusion
                from ragarena.retrieval.dense import DEFAULT_DENSE_MODELS, DenseRetriever

                doc_embs = np.load(emb_path, mmap_mode="r")
                doc_ids_emb = json.loads(meta_path.read_text(encoding="utf-8"))["doc_ids"]
                retriever = DenseRetriever(DEFAULT_DENSE_MODELS["dense_bge_small"])
                q_emb = retriever.encode_texts([query], is_query=True)[0]
                sims = np.asarray(doc_embs, dtype=np.float32) @ q_emb.astype(np.float32)
                top_idx = np.argpartition(-sims, min(100, len(sims) - 1))[:100]
                top_idx = top_idx[np.argsort(-sims[top_idx])]
                dense_scores = {doc_ids_emb[int(i)]: float(sims[int(i)]) for i in top_idx}
                stage_ms["dense_bge_retrieval_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

                if strategy == "dense_bge_small":
                    final_scores = dense_scores
                else:
                    t3 = time.perf_counter()
                    fused = zscore_fusion({"q": bm25_scores}, {"q": dense_scores}, alpha=0.45, top_k=max(20, top_k))
                    final_scores = fused["q"]
                    stage_ms["zscore_fusion_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

        ranked = sorted(final_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        hits = []
        allow_text = dataset in PERMISSIVE_DATASETS or self.local_raw_available
        for rank, (did, sc) in enumerate(ranked, start=1):
            doc = bundle.corpus.get(did)
            hits.append(
                {
                    "doc_id": did,
                    "rank": rank,
                    "score": round(float(sc), 5),
                    "title": (doc.title[:140] if doc and allow_text else f"Document {did}"),
                    "snippet": (doc.full_text[:450] if doc and allow_text else "Local raw text hidden."),
                }
            )

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return {
            "available": True,
            "mode": "full_local",
            "message": f"Executed live {strategy} retrieval over {len(bundle.corpus):,} {dataset} documents.",
            "dataset": dataset,
            "strategy": strategy,
            "query": query,
            "stage_latencies_ms": stage_ms,
            "total_latency_ms": total_ms,
            "hits": hits,
        }


@lru_cache(maxsize=1)
def get_store() -> ArtifactStore:
    return ArtifactStore()
