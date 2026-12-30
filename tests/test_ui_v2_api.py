"""Phase R3 tests: UI v2 endpoints AND exact numerical parity against /results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from api.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_ui_v2_endpoints_respond_and_validate() -> None:
    for path in ("/story", "/landscape", "/constellation", "/rail-grid"):
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} failed: {resp.text}"
        assert isinstance(resp.json(), dict)

    # Fetch a real HotpotQA query ID and test /rank-flow and /latency
    q_list = client.get("/queries/hotpotqa", params={"page_size": 5}).json()["items"]
    qid = q_list[0]["query_id"]

    rf = client.get(f"/rank-flow/hotpotqa/{qid}")
    assert rf.status_code == 200
    assert len(rf.json()["stage_labels"]) == 4
    assert len(rf.json()["strands"]) >= 1

    lat = client.get(f"/latency/hotpotqa/{qid}")
    assert lat.status_code == 200
    assert "hybrid_rrf_bge_rerank" in lat.json()["pipelines"]

    # 404 guards
    assert client.get("/rank-flow/unknown/q1").status_code == 404
    assert client.get("/latency/unknown/q1").status_code == 404


def test_ui_v2_artefacts_match_results_exactly() -> None:
    lb_df = pd.read_csv("results/leaderboard.csv")
    chunk_df = pd.read_csv("results/chunking/chunking_results.csv")
    router_src = json.loads(Path("results/router/router_results.json").read_text(encoding="utf-8"))
    judge_src = json.loads(Path("results/judges/judge_validation.json").read_text(encoding="utf-8"))

    # 1. Story numbers match /results
    story = client.get("/story").json()
    assert len(story["steps"]) == 7
    step_by_id = {s["id"]: s for s in story["steps"]}

    hz_rows = lb_df[lb_df["pipeline"] == "hybrid_zscore_bge"]
    hz_macro_rows = hz_rows[hz_rows["dataset"].isin(["macro", "macro_avg"])]
    hz_macro = float(hz_macro_rows["ndcg@10"].iloc[0]) if len(hz_macro_rows) else float(hz_rows["ndcg@10"].mean())
    assert abs(step_by_id["fusion"]["headline_value"] - hz_macro) < 1e-4

    ridge_ndcg = float(router_src["headline_models"]["ridge_lam0.015"]["ndcg@10"])
    assert abs(step_by_id["router"]["headline_value"] - ridge_ndcg) < 1e-4

    nli_auc = float(next(j for j in judge_src["judges"] if "nli" in j["judge"].lower())["roc_auc"])
    assert abs(step_by_id["faithfulness"]["headline_value"] - nli_auc) < 1e-4

    # 2. Landscape evaluated chunking points match chunking_results.csv AND contours marked estimated
    land = client.get("/landscape").json()
    assert land["tradeoffs_macro"]["surface"]["interpolated"] is True
    assert land["tradeoffs_macro"]["surface"]["label"] == "estimated"

    eval_pts = land["chunking_qasper"]["evaluated_points"]
    sample_pt = next(p for p in eval_pts if p["strategy"] == "fixed_256_o20" and p["retriever"] == "dense_bge_small")
    csv_val = float(
        chunk_df[
            (chunk_df["dataset"] == "qasper")
            & (chunk_df["strategy"] == "fixed_256_o20")
            & (chunk_df["retriever"] == "dense_bge_small")
        ]["ndcg@10"].iloc[0]
    )
    assert abs(sample_pt["doc_ndcg@10"] - csv_val) < 1e-4

    # 3. Constellation covers all 3,643 test queries and matches leaderboard macro nDCG@10
    constel = client.get("/constellation").json()
    assert constel["n_queries"] == 3643
    hz_pt = next(p for p in constel["points"] if p["pipeline"] == "hybrid_zscore_bge")
    assert abs(hz_pt["ndcg@10"] - hz_macro) < 1e-4

    # 4. Demo pack remains strictly under 50 MB
    total_mb = sum(p.stat().st_size for p in Path("artifacts").rglob("*") if p.is_file()) / (1024 * 1024)
    assert total_mb < 50.0
