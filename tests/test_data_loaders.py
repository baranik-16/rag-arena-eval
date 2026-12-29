"""Tests for dataset loaders, split integrity, and zero test leakage."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragarena.data.loaders import RAW_ROOT, load_dataset

DATASETS = ["scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper"]


def _data_available(ds: str) -> bool:
    return (RAW_ROOT / ds).exists() and any((RAW_ROOT / ds).iterdir())


@pytest.mark.parametrize("ds_name", DATASETS)
def test_dataset_loads_and_has_disjoint_splits(ds_name: str) -> None:
    if not _data_available(ds_name):
        pytest.skip(f"Raw data not present for {ds_name}")

    bundle = load_dataset(ds_name, raw_root=Path("data/raw"))
    assert len(bundle.corpus) > 100
    assert len(bundle.queries["test"]) > 50
    assert len(bundle.qrels["test"]) == len(bundle.queries["test"])

    train_ids = set(bundle.queries["train"].keys())
    dev_ids = set(bundle.queries["dev"].keys())
    test_ids = set(bundle.queries["test"].keys())

    # Strict zero query-ID overlap across splits
    assert train_ids.isdisjoint(test_ids), f"{ds_name}: train/test query ID overlap"
    assert dev_ids.isdisjoint(test_ids), f"{ds_name}: dev/test query ID overlap"
    assert train_ids.isdisjoint(dev_ids), f"{ds_name}: train/dev query ID overlap"

    # Every qrel doc_id must exist in corpus
    for split in ("train", "dev", "test"):
        for qid, rels in bundle.qrels[split].items():
            assert qid in bundle.queries[split]
            assert len(rels) >= 1
            for did, score in rels.items():
                assert did in bundle.corpus
                assert score > 0


def test_hotpotqa_multihop_and_answers() -> None:
    if not _data_available("hotpotqa"):
        pytest.skip("Raw HotpotQA data not present")
    bundle = load_dataset("hotpotqa")
    assert bundle.allow_text_redistribution is True
    # Most HotpotQA test questions require 2 supporting paragraphs
    multi_hop = sum(1 for rels in bundle.qrels["test"].values() if len(rels) >= 2)
    assert multi_hop / len(bundle.qrels["test"]) > 0.95
    with_answers = sum(1 for q in bundle.queries["test"].values() if q.answers)
    assert with_answers == len(bundle.queries["test"])


def test_qasper_long_docs_and_evidence_spans() -> None:
    if not _data_available("qasper"):
        pytest.skip("Raw Qasper data not present")
    bundle = load_dataset("qasper")
    assert bundle.allow_text_redistribution is True
    avg_len = sum(len(d.text.split()) for d in bundle.corpus.values()) / len(bundle.corpus)
    assert avg_len > 1500, "Qasper documents should be full-text papers"
    with_spans = sum(1 for q in bundle.queries["test"].values() if q.evidence_spans)
    assert with_spans > 100
    # Zero paper overlap between train and test
    train_docs = {next(iter(rels)) for rels in bundle.qrels["train"].values()}
    test_docs = {next(iter(rels)) for rels in bundle.qrels["test"].values()}
    assert train_docs.isdisjoint(test_docs)
