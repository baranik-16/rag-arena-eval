"""End-to-end API tests covering every endpoint, demo-pack mode, and licence compliance."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from api.main import app
from api.store import ArtifactStore, get_store
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_and_core_read_endpoints() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["router_model_loaded"] is True
    assert body["artifacts_count"] >= 10

    for path in (
        "/overview",
        "/datasets",
        "/pipelines",
        "/tradeoffs",
        "/importance",
        "/router",
        "/failures",
        "/judges",
        "/generation",
        "/metrics-info",
        "/chunking",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} failed: {resp.text}"
        assert isinstance(resp.json(), dict)


def test_leaderboard_sorting_and_filtering() -> None:
    r_macro = client.get("/leaderboard", params={"dataset": "macro", "metric": "ndcg@10"})
    assert r_macro.status_code == 200
    rows = r_macro.json()["rows"]
    assert len(rows) >= 15
    assert rows[0]["pipeline"] == "hybrid_zscore_bge"
    assert rows[0]["rank"] == 1

    # Lower-is-better latency sort
    r_lat = client.get("/leaderboard", params={"dataset": "macro", "metric": "latency_p95_ms"})
    assert r_lat.status_code == 200
    lat_rows = r_lat.json()["rows"]
    assert lat_rows[0]["latency_p95_ms"] <= lat_rows[1]["latency_p95_ms"]

    # Per-dataset
    r_hp = client.get("/leaderboard", params={"dataset": "hotpotqa", "metric": "ndcg@10"})
    assert r_hp.status_code == 200
    assert r_hp.json()["dataset"] == "hotpotqa"

    # Unknown dataset -> 404
    assert client.get("/leaderboard", params={"dataset": "unknown_ds"}).status_code == 404


def test_queries_pagination_detail_and_chunking_doc() -> None:
    r_list = client.get("/queries/hotpotqa", params={"page": 1, "page_size": 10})
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["total"] >= 100
    assert len(data["items"]) == 10
    assert data["text_redistributable"] is True

    qid = data["items"][0]["query_id"]
    r_det = client.get(f"/queries/hotpotqa/{qid}")
    assert r_det.status_code == 200
    detail = r_det.json()
    assert detail["query_id"] == qid
    assert "hybrid_zscore_bge" in detail["pipelines"]
    assert len(detail["rank_flow"]) >= 1

    # Filter by failure mode
    r_fail = client.get("/queries/hotpotqa", params={"failure": "multihop_partial", "page_size": 5})
    assert r_fail.status_code == 200
    assert r_fail.json()["total"] >= 1

    # Chunking doc detail
    r_ch = client.get("/chunking")
    doc_id = r_ch.json()["preview_docs"][0]["doc_id"]
    r_doc = client.get(f"/chunking/qasper/{doc_id}")
    assert r_doc.status_code == 200
    assert r_doc.json()["doc_id"] == doc_id
    assert len(r_doc.json()["evidence_spans"]) >= 1


def test_router_live_prediction() -> None:
    r = client.post(
        "/router/predict",
        json={"query": "How does z-score fusion compare to BM25 on multi-hop questions?", "latency_penalty": 0.015},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["recommended_strategy"] in {
        "bm25_default",
        "dense_bge_small",
        "hybrid_zscore_bge",
        "hybrid_rrf_bge_rerank",
    }
    assert len(body["predicted_ndcg10"]) == 4
    assert body["expected_latency_ms"] > 0


def test_demo_pack_mode_and_live_fallback() -> None:
    demo_store = ArtifactStore(force_demo_pack=True)
    app.dependency_overrides[get_store] = lambda: demo_store
    try:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["mode"] == "demo_pack"
        assert r_health.json()["local_raw_available"] is False

        r_live = client.post(
            "/live/retrieve",
            json={"dataset": "hotpotqa", "query": "Who founded Patek Philippe?", "strategy": "bm25_default"},
        )
        assert r_live.status_code == 200
        assert r_live.json()["available"] is False
        assert r_live.json()["mode"] == "demo_pack"
    finally:
        app.dependency_overrides.clear()


def test_artifacts_size_and_strict_licence_compliance() -> None:
    art_dir = Path("artifacts")
    total_mb = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    assert total_mb < 50.0, f"artifacts/ is {total_mb:.2f} MB (limit 50 MB)"

    # Non-redistributable datasets must NEVER contain raw query/snippet text in committed artifacts
    for restricted_ds in ("scifact", "fiqa", "nfcorpus"):
        gz_path = art_dir / "queries" / f"{restricted_ds}.json.gz"
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        for q in payload["queries"]:
            assert q["text_redistributable"] is False
            assert q["query_text"] is None
            for pdata in q["pipelines"].values():
                for item in pdata["top10"]:
                    assert item["snippet"] is None
