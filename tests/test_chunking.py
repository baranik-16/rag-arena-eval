"""Unit tests for Phase 5 chunking strategies, offsets, aggregation, and evidence-split rate."""

from __future__ import annotations

import numpy as np
import pytest

from ragarena.chunking.chunkers import (
    aggregate_chunk_run_to_docs,
    chunk_fixed_tokens,
    chunk_parent_child,
    chunk_recursive_structure,
    chunk_semantic_from_embeddings,
    chunk_sentence_based,
    compute_evidence_split_rate,
    evaluate_chunk_evidence_recall,
)

SAMPLE_DOC = (
    "Introduction to Transformer Models. Self-attention lets tokens attend globally across a sequence. "
    "This eliminates sequential recurrence bottlenecks during training.\n\n"
    "Methods and Architecture. We stack six encoder layers with eight attention heads per layer. "
    "Positional encodings inject order information into token representations. "
    "Training uses Adam with warmup over four thousand steps.\n\n"
    "Experimental Results. Our model achieves 28.4 BLEU on WMT14 English-to-German translation. "
    "Ablations confirm multi-head attention outperforms single-head attention by 0.9 BLEU."
)


def test_fixed_sentence_recursive_and_parent_child_offsets() -> None:
    for chunks in [
        chunk_fixed_tokens("doc1", SAMPLE_DOC, chunk_size=20, overlap_ratio=0.0),
        chunk_fixed_tokens("doc1", SAMPLE_DOC, chunk_size=20, overlap_ratio=0.2),
        chunk_sentence_based("doc1", SAMPLE_DOC, target_tokens=30, sentence_overlap=1),
        chunk_recursive_structure("doc1", SAMPLE_DOC, target_tokens=30),
        chunk_parent_child("doc1", SAMPLE_DOC, child_size=15, parent_size=40),
    ]:
        assert len(chunks) >= 2
        for ch in chunks:
            assert ch.doc_id == "doc1"
            assert SAMPLE_DOC[ch.start_char : ch.end_char] == ch.text
            assert ch.n_tokens > 0


def test_semantic_chunker_splits_at_similarity_drop() -> None:
    spans = [(0, 40, 10), (41, 80, 10), (81, 120, 10), (121, 160, 10)]
    text = "a" * 165
    # Two identical topic clusters with sharp drop between sent 1 and sent 2
    embs = np.array(
        [[1.0, 0.0], [0.99, 0.05], [0.0, 1.0], [0.05, 0.99]],
        dtype=np.float32,
    )
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    chunks = chunk_semantic_from_embeddings(
        "d1", text, spans, embs, percentile_threshold=25.0, min_tokens=10, max_tokens=50
    )
    assert len(chunks) == 2
    assert chunks[0].end_char == 80
    assert chunks[1].start_char == 81


def test_evidence_split_rate_and_aggregation() -> None:
    chunks = chunk_fixed_tokens("doc1", SAMPLE_DOC, chunk_size=18, overlap_ratio=0.0)
    # Find a span right across the boundary between chunk 0 and chunk 1
    b_pos = chunks[0].end_char
    split_span = {"doc_id": "doc1", "start_char": max(0, b_pos - 25), "end_char": b_pos + 25}
    intact_span = {"doc_id": "doc1", "start_char": 0, "end_char": 20}

    res = compute_evidence_split_rate({"doc1": chunks}, [split_span, intact_span])
    assert res["n_spans"] == 2
    assert res["n_split"] == 1
    assert res["evidence_split_rate"] == pytest.approx(0.5)

    # Aggregation max_score
    c_to_d = {c.chunk_id: c.doc_id for c in chunks}
    doc_run = aggregate_chunk_run_to_docs({"q1": {chunks[0].chunk_id: 0.4, chunks[1].chunk_id: 0.9}}, c_to_d)
    assert doc_run["q1"]["doc1"] == pytest.approx(0.9)

    # Evidence span recall
    c_lookup = {c.chunk_id: c for c in chunks}
    rec = evaluate_chunk_evidence_recall(
        {"q1": {chunks[0].chunk_id: 0.9}},
        c_lookup,
        {"q1": [intact_span]},
        ks=(1, 5),
    )
    assert rec["span_recall@1"] == 1.0
