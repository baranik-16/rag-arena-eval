"""Document chunking strategies with exact character-offset tracking and evidence-split analysis."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

_WORD_RE = re.compile(r"\S+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"])")


@dataclass(frozen=True)
class Chunk:
    """Single chunk linked back to its source document via exact character offsets."""

    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    n_tokens: int
    parent_id: str | None = None
    parent_text: str | None = None


def _word_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def chunk_fixed_tokens(
    doc_id: str,
    text: str,
    *,
    chunk_size: int = 256,
    overlap_ratio: float = 0.0,
) -> list[Chunk]:
    """Fixed whitespace-token window chunker with configurable overlap."""
    spans = _word_spans(text)
    if not spans:
        return []
    overlap = int(round(chunk_size * overlap_ratio))
    step = max(1, chunk_size - overlap)
    chunks: list[Chunk] = []
    idx = 0
    pos = 0
    n = len(spans)
    while pos < n:
        end_pos = min(n, pos + chunk_size)
        s_char = spans[pos][0]
        e_char = spans[end_pos - 1][1]
        sub = text[s_char:e_char]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}__c{idx}",
                doc_id=doc_id,
                text=sub,
                start_char=s_char,
                end_char=e_char,
                n_tokens=end_pos - pos,
            )
        )
        idx += 1
        if end_pos >= n:
            break
        pos += step
    return chunks


def _sentence_spans(text: str) -> list[tuple[int, int, int]]:
    """Return list of (start_char, end_char, n_tokens) for sentences in text."""
    out: list[tuple[int, int, int]] = []
    # Split first by double newlines (paragraphs), then sentences inside each paragraph
    for p_match in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text):
        p_start = p_match.start()
        p_text = p_match.group(0)
        cursor = 0
        for split_m in _SENT_SPLIT_RE.finditer(p_text):
            seg = p_text[cursor : split_m.start()].strip()
            if seg:
                rel_s = p_text.find(seg, cursor)
                out.append((p_start + rel_s, p_start + rel_s + len(seg), len(seg.split())))
            cursor = split_m.end()
        tail = p_text[cursor:].strip()
        if tail:
            rel_s = p_text.find(tail, cursor)
            out.append((p_start + rel_s, p_start + rel_s + len(tail), len(tail.split())))
    return out


def chunk_sentence_based(
    doc_id: str,
    text: str,
    *,
    target_tokens: int = 256,
    sentence_overlap: int = 1,
) -> list[Chunk]:
    """Pack complete sentences up to ``target_tokens`` without cutting mid-sentence."""
    sents = _sentence_spans(text)
    if not sents:
        return chunk_fixed_tokens(doc_id, text, chunk_size=target_tokens, overlap_ratio=0.0)

    chunks: list[Chunk] = []
    n = len(sents)
    i = 0
    idx = 0
    while i < n:
        tok_sum = 0
        j = i
        while j < n and (tok_sum + sents[j][2] <= target_tokens or j == i):
            tok_sum += sents[j][2]
            j += 1
        s_char = sents[i][0]
        e_char = sents[j - 1][1]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}__s{idx}",
                doc_id=doc_id,
                text=text[s_char:e_char],
                start_char=s_char,
                end_char=e_char,
                n_tokens=tok_sum,
            )
        )
        idx += 1
        if j >= n:
            break
        i = max(i + 1, j - sentence_overlap)
    return chunks


def chunk_recursive_structure(
    doc_id: str,
    text: str,
    *,
    target_tokens: int = 256,
) -> list[Chunk]:
    """Structure-aware recursive splitter: paragraphs -> sentences -> fixed tokens."""
    paras = [
        (m.start(), m.end(), len(m.group(0).split()))
        for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text)
        if m.group(0).strip()
    ]
    if not paras:
        return chunk_fixed_tokens(doc_id, text, chunk_size=target_tokens)

    # First break any oversized paragraph into sentence groups or fixed windows
    units: list[tuple[int, int, int]] = []
    for ps, pe, ptok in paras:
        if ptok <= target_tokens:
            units.append((ps, pe, ptok))
        else:
            sub_chunks = chunk_sentence_based(
                doc_id, text[ps:pe], target_tokens=target_tokens, sentence_overlap=0
            )
            for sc in sub_chunks:
                if sc.n_tokens <= int(target_tokens * 1.35):
                    units.append((ps + sc.start_char, ps + sc.end_char, sc.n_tokens))
                else:
                    for fc in chunk_fixed_tokens(
                        doc_id, text[ps + sc.start_char : ps + sc.end_char], chunk_size=target_tokens
                    ):
                        units.append(
                            (
                                ps + sc.start_char + fc.start_char,
                                ps + sc.start_char + fc.end_char,
                                fc.n_tokens,
                            )
                        )

    # Greedily merge adjacent short paragraphs/units up to target_tokens
    chunks: list[Chunk] = []
    idx = 0
    i = 0
    while i < len(units):
        tok_sum = units[i][2]
        j = i + 1
        while j < len(units) and tok_sum + units[j][2] <= target_tokens:
            tok_sum += units[j][2]
            j += 1
        s_char = units[i][0]
        e_char = units[j - 1][1]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}__r{idx}",
                doc_id=doc_id,
                text=text[s_char:e_char],
                start_char=s_char,
                end_char=e_char,
                n_tokens=tok_sum,
            )
        )
        idx += 1
        i = j
    return chunks


def chunk_semantic_from_embeddings(
    doc_id: str,
    text: str,
    sent_spans: Sequence[tuple[int, int, int]],
    sent_embs: np.ndarray,
    *,
    percentile_threshold: float = 20.0,
    min_tokens: int = 64,
    max_tokens: int = 384,
) -> list[Chunk]:
    """Create semantic chunks by splitting where adjacent sentence cosine similarity dips."""
    n = len(sent_spans)
    if n == 0:
        return chunk_fixed_tokens(doc_id, text, chunk_size=256)
    if n == 1:
        s, e, tok = sent_spans[0]
        return [Chunk(f"{doc_id}__sem0", doc_id, text[s:e], s, e, tok)]

    # Adjacent cosine similarities (assumes L2-normalized embeddings)
    sims = np.sum(sent_embs[:-1] * sent_embs[1:], axis=1)
    thresh = float(np.percentile(sims, percentile_threshold))

    chunks: list[Chunk] = []
    start_i = 0
    tok_sum = sent_spans[0][2]
    idx = 0

    for i in range(1, n):
        sim = float(sims[i - 1])
        next_tok = sent_spans[i][2]
        should_split = (sim <= thresh and tok_sum >= min_tokens) or (
            tok_sum + next_tok > max_tokens and tok_sum >= min_tokens
        )
        if should_split:
            s_char = sent_spans[start_i][0]
            e_char = sent_spans[i - 1][1]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}__sem{idx}",
                    doc_id=doc_id,
                    text=text[s_char:e_char],
                    start_char=s_char,
                    end_char=e_char,
                    n_tokens=tok_sum,
                )
            )
            idx += 1
            start_i = i
            tok_sum = next_tok
        else:
            tok_sum += next_tok

    s_char = sent_spans[start_i][0]
    e_char = sent_spans[n - 1][1]
    chunks.append(
        Chunk(
            chunk_id=f"{doc_id}__sem{idx}",
            doc_id=doc_id,
            text=text[s_char:e_char],
            start_char=s_char,
            end_char=e_char,
            n_tokens=tok_sum,
        )
    )
    return chunks


def chunk_parent_child(
    doc_id: str,
    text: str,
    *,
    child_size: int = 128,
    parent_size: int = 512,
    parent_overlap: float = 0.1,
) -> list[Chunk]:
    """Parent-document chunker: index 128-token child chunks linked to 512-token parent blocks."""
    parents = chunk_fixed_tokens(doc_id, text, chunk_size=parent_size, overlap_ratio=parent_overlap)
    children: list[Chunk] = []
    c_idx = 0
    for p_idx, parent in enumerate(parents):
        pid = f"{doc_id}__p{p_idx}"
        sub_children = chunk_fixed_tokens(doc_id, parent.text, chunk_size=child_size, overlap_ratio=0.0)
        for ch in sub_children:
            children.append(
                Chunk(
                    chunk_id=f"{doc_id}__pc{c_idx}",
                    doc_id=doc_id,
                    text=ch.text,
                    start_char=parent.start_char + ch.start_char,
                    end_char=parent.start_char + ch.end_char,
                    n_tokens=ch.n_tokens,
                    parent_id=pid,
                    parent_text=parent.text,
                )
            )
            c_idx += 1
    return children


def aggregate_chunk_run_to_docs(
    chunk_run: Mapping[str, Mapping[str, float]],
    chunk_to_doc: Mapping[str, str],
    *,
    top_k: int = 100,
) -> dict[str, dict[str, float]]:
    """Aggregate chunk-level retrieval scores back to source documents via max_score."""
    doc_run: dict[str, dict[str, float]] = {}
    for qid, scores in chunk_run.items():
        best_per_doc: dict[str, float] = {}
        for cid, sc in scores.items():
            did = chunk_to_doc[cid]
            prev = best_per_doc.get(did)
            if prev is None or sc > prev:
                best_per_doc[did] = float(sc)
        ranked = sorted(best_per_doc.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        doc_run[qid] = dict(ranked)
    return doc_run


def compute_evidence_split_rate(
    chunks_by_doc: Mapping[str, Sequence[Chunk]],
    evidence_spans: Sequence[Mapping[str, object]],
    *,
    use_parent_bounds: bool = False,
) -> dict[str, float | int]:
    """Measure how often a chunk boundary cuts across a gold evidence character span.

    A span [es, ee] is considered *intact* (not split) if there exists at least one chunk
    [cs, ce] in its document that contains >= 90% of the span's characters.
    """
    total = 0
    split_count = 0
    for sp in evidence_spans:
        doc_id = str(sp["doc_id"])
        es = int(sp["start_char"])  # type: ignore[arg-type]
        ee = int(sp["end_char"])  # type: ignore[arg-type]
        span_len = max(1, ee - es)
        doc_chunks = chunks_by_doc.get(doc_id)
        if not doc_chunks:
            continue
        total += 1
        max_cov = 0.0
        for ch in doc_chunks:
            cs, ce = ch.start_char, ch.end_char
            if use_parent_bounds and ch.parent_text is not None:
                # Parent chunk always covers at least its child; approximate using child + parent length
                ce = max(ce, cs + len(ch.parent_text))
            overlap = max(0, min(ee, ce) - max(es, cs))
            cov = overlap / span_len
            if cov > max_cov:
                max_cov = cov
        if max_cov < 0.90:
            split_count += 1

    return {
        "n_spans": total,
        "n_split": split_count,
        "evidence_split_rate": round(split_count / total, 5) if total > 0 else 0.0,
    }


def evaluate_chunk_evidence_recall(
    chunk_run: Mapping[str, Mapping[str, float]],
    chunk_lookup: Mapping[str, Chunk],
    query_evidence: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    ks: Sequence[int] = (5, 10),
    min_overlap: float = 0.5,
) -> dict[str, float]:
    """Fraction of queries with spans where top-k retrieved chunks cover >=50% of a gold span."""
    valid_qids = [qid for qid, spans in query_evidence.items() if spans]
    if not valid_qids:
        return {f"span_recall@{k}": 0.0 for k in ks}

    out: dict[str, float] = {}
    for k in ks:
        hits = 0
        for qid in valid_qids:
            scores = chunk_run.get(qid, {})
            top_cids = [
                cid for cid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            ]
            spans = query_evidence[qid]
            found = False
            for cid in top_cids:
                ch = chunk_lookup.get(cid)
                if ch is None:
                    continue
                for sp in spans:
                    if str(sp["doc_id"]) != ch.doc_id:
                        continue
                    es = int(sp["start_char"])  # type: ignore[arg-type]
                    ee = int(sp["end_char"])  # type: ignore[arg-type]
                    span_len = max(1, ee - es)
                    # For parent-child, check parent text containment or child overlap
                    if ch.parent_text is not None and str(sp.get("text", "")) in ch.parent_text:
                        found = True
                        break
                    ov = max(0, min(ee, ch.end_char) - max(es, ch.start_char))
                    if ov / span_len >= min_overlap:
                        found = True
                        break
                if found:
                    break
            if found:
                hits += 1
        out[f"span_recall@{k}"] = round(hits / len(valid_qids), 5)
    return out
