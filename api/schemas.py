"""Typed Pydantic v2 request/response schemas for the RAG Arena API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    mode: str  # "full_local" or "demo_pack"
    local_raw_available: bool
    local_indexes_available: bool
    router_model_loaded: bool
    artifacts_count: int


class RouterPredictRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    latency_penalty: float = Field(default=0.015, ge=0.0, le=0.2)


class RouterPredictResponse(BaseModel):
    query: str
    recommended_strategy: str
    recommended_label: str
    recommended_family: str
    predicted_ndcg10: dict[str, float]
    utility_scores: dict[str, float]
    expected_latency_ms: float
    latency_penalty: float
    features: dict[str, float]
    inference_ms: float


class LiveRetrieveRequest(BaseModel):
    dataset: str = Field(default="hotpotqa", pattern="^(scifact|fiqa|nfcorpus|hotpotqa|qasper)$")
    query: str = Field(..., min_length=2, max_length=1000)
    strategy: str = Field(
        default="hybrid_zscore_bge",
        pattern="^(bm25_default|dense_bge_small|hybrid_zscore_bge)$",
    )
    top_k: int = Field(default=5, ge=1, le=20)


class LiveRetrieveHit(BaseModel):
    doc_id: str
    rank: int
    score: float
    title: str
    snippet: str


class LiveRetrieveResponse(BaseModel):
    available: bool
    mode: str
    message: str
    dataset: str
    strategy: str
    query: str
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    hits: list[LiveRetrieveHit] = Field(default_factory=list)


class PaginatedQueriesResponse(BaseModel):
    dataset: str
    total: int
    page: int
    page_size: int
    total_pages: int
    text_redistributable: bool
    local_hydrated: bool
    items: list[dict[str, Any]]
