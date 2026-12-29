"""Automated leakage guard tests ensuring zero train/dev/test query or passage overlap."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragarena.data.loaders import RAW_ROOT, load_dataset
from ragarena.finetune.mining import (
    assert_zero_leakage,
    build_dense_hard_negatives,
    build_leakage_free_triplets,
)
from ragarena.retrieval.dense import DEFAULT_DENSE_MODELS


def test_mined_triplets_have_zero_test_leakage_on_scifact() -> None:
    if not (RAW_ROOT / "scifact").exists():
        pytest.skip("SciFact raw data not present")
    bundle = load_dataset("scifact")
    triplets = build_leakage_free_triplets(bundle, max_queries=150, negatives_per_pos=2, seed=42)
    assert len(triplets) >= 100
    assert_zero_leakage(triplets, bundle)


def test_mined_triplets_have_zero_test_leakage_on_fiqa() -> None:
    if not (RAW_ROOT / "fiqa").exists():
        pytest.skip("FiQA raw data not present")
    bundle = load_dataset("fiqa")
    triplets = build_leakage_free_triplets(bundle, max_queries=250, negatives_per_pos=2, seed=42)
    assert len(triplets) >= 200
    assert_zero_leakage(triplets, bundle)


def test_dense_mined_negatives_have_zero_test_leakage_on_fiqa() -> None:
    if not (Path("data/processed/embeddings/fiqa/dense_bge_small.npy")).exists():
        pytest.skip("Cached FiQA BGE embeddings not present")
    bundle = load_dataset("fiqa")
    triplets, groups = build_dense_hard_negatives(
        bundle, DEFAULT_DENSE_MODELS["dense_bge_small"], max_queries=120, seed=42
    )
    assert len(triplets) >= 80
    assert len(groups) >= 80
    assert_zero_leakage(triplets, bundle, groups=groups)
