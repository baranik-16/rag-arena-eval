"""RAG Arena FastAPI service serving precomputed /artifacts and optional live inference."""

from __future__ import annotations

import math
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    HealthResponse,
    LiveRetrieveRequest,
    LiveRetrieveResponse,
    PaginatedQueriesResponse,
    RouterPredictRequest,
    RouterPredictResponse,
)
from api.store import VALID_DATASETS, ArtifactStore, get_store

app = FastAPI(
    title="RAG Arena API",
    description="Evaluation-first empirical study of RAG pipelines across BEIR, HotpotQA, and Qasper.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LOWER_IS_BETTER_METRICS = {"latency_p50_ms", "latency_p95_ms", "cost_usd_per_10k"}
StoreDep = Annotated[ArtifactStore, Depends(get_store)]


@app.get("/health", response_model=HealthResponse)
def health(store: StoreDep) -> HealthResponse:
    artifacts_count = sum(1 for p in store.artifacts_dir.rglob("*") if p.is_file())
    mode = "full_local" if store.local_raw_available else "demo_pack"
    return HealthResponse(
        status="ok",
        mode=mode,
        local_raw_available=store.local_raw_available,
        local_indexes_available=store.local_indexes_available,
        router_model_loaded=store.get_router_bundle() is not None,
        artifacts_count=artifacts_count,
    )


@app.get("/overview")
def get_overview(store: StoreDep) -> dict[str, Any]:
    return store.load_json("overview.json")


@app.get("/datasets")
def get_datasets(store: StoreDep) -> dict[str, Any]:
    return store.load_json("datasets.json")


@app.get("/pipelines")
def get_pipelines(store: StoreDep) -> dict[str, Any]:
    return store.load_json("pipelines.json")


@app.get("/leaderboard")
def get_leaderboard(
    store: StoreDep,
    dataset: str = Query(default="macro"),
    metric: str = Query(default="ndcg@10"),
) -> dict[str, Any]:
    lb = store.load_json("leaderboard.json")
    if dataset == "macro":
        rows = list(lb["macro"])
    elif dataset in lb["per_dataset"]:
        rows = list(lb["per_dataset"][dataset])
    else:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'.")

    lower_better = metric in LOWER_IS_BETTER_METRICS

    def _sort_key(row: dict[str, Any]) -> tuple[int, float]:
        val = row.get(metric)
        if val is None:
            return (1, 0.0)
        return (0, float(val) if lower_better else -float(val))

    rows.sort(key=_sort_key)
    ranked_rows = [{**row, "rank": idx} for idx, row in enumerate(rows, start=1)]

    return {
        "dataset": dataset,
        "metric": metric,
        "lower_is_better": lower_better,
        "rows": ranked_rows,
        "selection": lb["selection"],
        "significance_vs_bm25": lb["significance_vs_bm25"],
    }


@app.get("/queries/{dataset}", response_model=PaginatedQueriesResponse)
def list_queries(
    dataset: str,
    store: StoreDep,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    failure: str | None = Query(default=None),
    pipeline: str = Query(default="hybrid_zscore_bge"),
    search: str | None = Query(default=None),
) -> PaginatedQueriesResponse:
    if dataset not in VALID_DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'.")
    payload = store.load_json(f"queries/{dataset}.json")
    queries: list[dict[str, Any]] = payload["queries"]

    filtered = []
    search_low = search.strip().lower() if search else None
    for q in queries:
        if failure and failure != "all":
            cat = q.get("failures_by_pipeline", {}).get(pipeline, q.get("primary_failure"))
            if cat != failure:
                continue
        if search_low:
            hay = f"{q['query_id']} {q.get('query_text') or ''} {q.get('query_label') or ''}".lower()
            if search_low not in hay:
                continue
        filtered.append(q)

    total = len(filtered)
    total_pages = max(1, math.ceil(total / page_size))
    start = (page - 1) * page_size
    page_items = filtered[start : start + page_size]

    # Slim list payload (omit bulky top10 passages on list view; detail endpoint returns full top10)
    compact_items = []
    hydrated_any = False
    for q in page_items:
        q_hyd, did_hyd = store.hydrate_query_record(dataset, q)
        hydrated_any = hydrated_any or did_hyd
        p_summary = {
            pname: {
                "ndcg@10": pdata["ndcg@10"],
                "best_gold_rank": pdata["best_gold_rank"],
                "gold_hits@10": pdata["gold_hits@10"],
                "failure_category": pdata["failure_category"],
            }
            for pname, pdata in q_hyd["pipelines"].items()
        }
        compact_items.append(
            {
                "dataset": dataset,
                "query_id": q_hyd["query_id"],
                "text_redistributable": q_hyd["text_redistributable"],
                "query_text": q_hyd.get("query_text"),
                "query_label": q_hyd["query_label"],
                "n_gold": q_hyd["n_gold"],
                "primary_failure": q_hyd["primary_failure"],
                "failures_by_pipeline": q_hyd["failures_by_pipeline"],
                "pipeline_summary": p_summary,
                "has_qa_sample": "qa_sample" in q_hyd,
            }
        )

    return PaginatedQueriesResponse(
        dataset=dataset,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        text_redistributable=bool(queries[0]["text_redistributable"]) if queries else False,
        local_hydrated=hydrated_any,
        items=compact_items,
    )


@app.get("/queries/{dataset}/{query_id}")
def get_query_detail(
    dataset: str,
    query_id: str,
    store: StoreDep,
) -> dict[str, Any]:
    if dataset not in VALID_DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'.")
    payload = store.load_json(f"queries/{dataset}.json")
    for q in payload["queries"]:
        if q["query_id"] == query_id:
            q_hyd, _ = store.hydrate_query_record(dataset, q)
            return q_hyd
    raise HTTPException(status_code=404, detail=f"Query '{query_id}' not found in '{dataset}'.")


@app.get("/chunking")
def get_chunking_summary(store: StoreDep) -> dict[str, Any]:
    data = store.load_json("chunking.json")
    docs = [
        {
            "dataset": p["dataset"],
            "doc_id": p["doc_id"],
            "title": p["title"],
            "licence": p["licence"],
            "total_doc_chars": p["total_doc_chars"],
            "n_evidence_spans": len(p["evidence_spans"]),
            "strategies": list(p["strategies"].keys()),
        }
        for p in data["previews"]
    ]
    return {"results": data["results"], "preview_docs": docs}


@app.get("/chunking/{dataset}/{doc_id}")
def get_chunking_doc(
    dataset: str,
    doc_id: str,
    store: StoreDep,
) -> dict[str, Any]:
    data = store.load_json("chunking.json")
    for p in data["previews"]:
        if p["dataset"] == dataset and p["doc_id"] == doc_id:
            return p
    raise HTTPException(status_code=404, detail=f"Chunk preview '{dataset}/{doc_id}' not found.")


@app.get("/tradeoffs")
def get_tradeoffs(store: StoreDep) -> dict[str, Any]:
    return store.load_json("tradeoffs.json")


@app.get("/importance")
def get_importance(store: StoreDep) -> dict[str, Any]:
    return store.load_json("importance.json")


@app.get("/router")
def get_router(store: StoreDep) -> dict[str, Any]:
    return store.load_json("router.json")


@app.post("/router/predict", response_model=RouterPredictResponse)
def predict_router(
    req: RouterPredictRequest,
    store: StoreDep,
) -> RouterPredictResponse:
    try:
        res = store.predict_route(req.query, latency_penalty=req.latency_penalty)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RouterPredictResponse(**res)


@app.get("/failures")
def get_failures(store: StoreDep) -> dict[str, Any]:
    return store.load_json("failures.json")


@app.get("/judges")
def get_judges(store: StoreDep) -> dict[str, Any]:
    return store.load_json("judges.json")


@app.get("/generation")
def get_generation(store: StoreDep) -> dict[str, Any]:
    return store.load_json("generation.json")


@app.get("/metrics-info")
def get_metrics_info(store: StoreDep) -> dict[str, Any]:
    return store.load_json("metrics_info.json")


@app.post("/live/retrieve", response_model=LiveRetrieveResponse)
def live_retrieve(
    req: LiveRetrieveRequest,
    store: StoreDep,
) -> LiveRetrieveResponse:
    res = store.run_live_retrieve(
        dataset=req.dataset,
        query=req.query,
        strategy=req.strategy,
        top_k=req.top_k,
    )
    return LiveRetrieveResponse(**res)


# ============================================================================
# UI v2 Additive Endpoints (Phases R3-R5) — zero breaking changes to v1 API
# ============================================================================


@app.get("/story")
def get_story(store: StoreDep) -> dict[str, Any]:
    return store.load_json("story.json")


@app.get("/landscape")
def get_landscape(store: StoreDep) -> dict[str, Any]:
    return store.load_json("landscape.json")


@app.get("/constellation")
def get_constellation(store: StoreDep) -> dict[str, Any]:
    return store.load_json("constellation.json")


@app.get("/rail-grid")
def get_rail_grid(store: StoreDep) -> dict[str, Any]:
    return store.load_json("rail_grid.json")


@app.get("/rank-flow/{dataset}/{query_id}")
def get_rank_flow(dataset: str, query_id: str, store: StoreDep) -> dict[str, Any]:
    if dataset not in VALID_DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'.")
    payload = store.load_json(f"queries/{dataset}.json")
    target = next((q for q in payload["queries"] if q["query_id"] == query_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Query '{query_id}' not found in '{dataset}'.")

    stages = ["bm25_default", "dense_bge_small", "hybrid_zscore_bge", "hybrid_rrf_bge_rerank"]
    stage_labels = ["BM25", "BGE Dense", "Z-Score Fusion", "Cross-Encoder Rerank"]

    # Build enriched strand trajectories with explicit "dropped_at" stage where a gold doc falls past top-10
    strands = []
    for rf in target["rank_flow"]:
        ranks = [rf["bm25_rank"], rf["dense_rank"], rf["fused_rank"], rf["rerank_rank"]]
        dropped_stage: str | None = None
        if rf["is_gold"]:
            for idx, r in enumerate(ranks):
                if r is None or r > 10:
                    dropped_stage = stage_labels[idx]
                    break
        strands.append(
            {
                "doc_id": rf["doc_id"],
                "is_gold": rf["is_gold"],
                "ranks": ranks,
                "dropped_at": dropped_stage,
            }
        )

    return {
        "dataset": dataset,
        "query_id": query_id,
        "query_label": target["query_label"],
        "text_redistributable": target["text_redistributable"],
        "stages": stages,
        "stage_labels": stage_labels,
        "strands": strands,
    }


@app.get("/latency/{dataset}/{query_id}")
def get_query_latency(dataset: str, query_id: str, store: StoreDep) -> dict[str, Any]:
    if dataset not in VALID_DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'.")
    lat_data = store.load_json("latency_breakdown.json")
    ds_entry = lat_data["datasets"].get(dataset)
    if ds_entry is None:
        raise HTTPException(status_code=404, detail=f"No latency breakdown for '{dataset}'.")
    return {
        "dataset": dataset,
        "query_id": query_id,
        "hardware": lat_data["hardware"],
        "pipelines": ds_entry,
    }
