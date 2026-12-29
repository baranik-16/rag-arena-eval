"""Standalone FAISS HNSW vs Exact Brute-Force ablation on FiQA-2018 (57,638 docs).

Runs in a clean process without PyTorch loaded to avoid Windows OpenMP DLL collisions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ragarena.data.loaders import load_dataset
from ragarena.evaluation import evaluate_run

EMB_DIR = Path("data/processed/embeddings/fiqa")
OUT_PATH = Path("results/faiss_ablation.json")


def main() -> None:
    bundle = load_dataset("fiqa")
    test_qrels = bundle.qrels["test"]

    doc_embs = np.ascontiguousarray(np.load(EMB_DIR / "dense_bge_small.npy"), dtype=np.float32)
    meta = json.loads((EMB_DIR / "dense_bge_small_meta.json").read_text(encoding="utf-8"))
    doc_ids: list[str] = meta["doc_ids"]

    q_embs = np.ascontiguousarray(
        np.load(EMB_DIR / "dense_bge_small_test_queries.npy"), dtype=np.float32
    )
    qids: list[str] = json.loads(
        (EMB_DIR / "dense_bge_small_test_qids.json").read_text(encoding="utf-8")
    )

    # Exact brute-force search
    exact_run: dict[str, dict[str, float]] = {}
    exact_ms: list[float] = []
    for qi, qid in enumerate(qids):
        t0 = time.perf_counter()
        sc = doc_embs @ q_embs[qi]
        top_idx = np.argpartition(sc, -100)[-100:]
        pairs = [(doc_ids[i], float(sc[i])) for i in top_idx]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        exact_ms.append((time.perf_counter() - t0) * 1000.0)
        exact_run[qid] = dict(pairs)

    exact_macro, _ = evaluate_run(test_qrels, exact_run, ks=(10, 100))
    comparisons: list[dict[str, Any]] = [
        {
            "method": "Exact Brute-Force (NumPy)",
            "ndcg@10": round(exact_macro["ndcg@10"], 5),
            "recall@10": round(exact_macro["recall@10"], 5),
            "recall@100": round(exact_macro["recall@100"], 5),
            "search_p50_ms": round(float(np.percentile(exact_ms, 50)), 4),
            "search_p95_ms": round(float(np.percentile(exact_ms, 95)), 4),
            "index_build_s": 0.0,
        }
    ]

    dim = doc_embs.shape[1]
    t0 = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 128
    index.add(doc_embs)
    build_s = time.perf_counter() - t0

    for ef in (32, 64, 128):
        index.hnsw.efSearch = ef
        hnsw_run: dict[str, dict[str, float]] = {}
        hnsw_ms: list[float] = []
        for qi, qid in enumerate(qids):
            t1 = time.perf_counter()
            dists, idxs = index.search(q_embs[qi : qi + 1], 100)
            hnsw_ms.append((time.perf_counter() - t1) * 1000.0)
            hnsw_run[qid] = {
                doc_ids[int(di)]: float(sc)
                for di, sc in zip(idxs[0], dists[0], strict=True)
                if int(di) >= 0
            }
        macro, _ = evaluate_run(test_qrels, hnsw_run, ks=(10, 100))
        comparisons.append(
            {
                "method": f"FAISS HNSW (M=32, efSearch={ef})",
                "ndcg@10": round(macro["ndcg@10"], 5),
                "recall@10": round(macro["recall@10"], 5),
                "recall@100": round(macro["recall@100"], 5),
                "search_p50_ms": round(float(np.percentile(hnsw_ms, 50)), 4),
                "search_p95_ms": round(float(np.percentile(hnsw_ms, 95)), 4),
                "index_build_s": round(build_s, 3),
            }
        )

    payload = {
        "dataset": "fiqa",
        "n_docs": len(doc_ids),
        "model": meta["model"],
        "comparisons": comparisons,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
