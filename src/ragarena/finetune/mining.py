"""Leakage-free hard negative mining (BM25 and dense-mined) with false-negative filtering."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragarena.data.loaders import DatasetBundle
from ragarena.retrieval.bm25 import BM25Retriever
from ragarena.retrieval.dense import DenseModelSpec, DenseRetriever


@dataclass(frozen=True)
class MinedTriplet:
    """Single (query, positive, hard_negative) training example with IDs for leakage auditing."""

    query_id: str
    query_text: str
    pos_doc_id: str
    pos_text: str
    neg_doc_id: str
    neg_text: str


@dataclass(frozen=True)
class MinedGroup:
    """Single query with 1 positive and K hard/random negatives for listwise ranking loss."""

    query_id: str
    query_text: str
    pos_doc_id: str
    pos_text: str
    neg_doc_ids: tuple[str, ...]
    neg_texts: tuple[str, ...]


def build_leakage_free_triplets(
    bundle: DatasetBundle,
    *,
    max_queries: int = 3000,
    negatives_per_pos: int = 2,
    fn_score_ratio: float = 0.90,
    seed: int = 42,
) -> list[MinedTriplet]:
    """Mine BM25 hard negatives strictly from the train split with zero test leakage."""
    rng = random.Random(seed)
    test_qids = set(bundle.queries["test"].keys())
    dev_qids = set(bundle.queries["dev"].keys())
    blocked_qtexts = {
        " ".join(q.text.lower().split())
        for sp in ("dev", "test")
        for q in bundle.queries[sp].values()
    }
    test_gold_docs = {did for rels in bundle.qrels["test"].values() for did in rels}
    all_known_pos_by_q = {
        qid: set(rels.keys())
        for sp in ("train", "dev", "test")
        for qid, rels in bundle.qrels[sp].items()
    }

    allowed_corpus = {
        did: doc.full_text for did, doc in bundle.corpus.items() if did not in test_gold_docs
    }
    allowed_doc_ids = list(allowed_corpus.keys())
    bm25 = BM25Retriever(k1=1.5, b=0.75, idf_mode="lucene").fit(allowed_corpus)

    train_qids = sorted(bundle.queries["train"].keys())
    rng.shuffle(train_qids)

    triplets: list[MinedTriplet] = []
    used_queries = 0

    for qid in train_qids:
        if used_queries >= max_queries:
            break
        if qid in test_qids or qid in dev_qids:
            continue
        q_item = bundle.queries["train"][qid]
        if " ".join(q_item.text.lower().split()) in blocked_qtexts:
            continue

        pos_ids = [
            did
            for did in bundle.qrels["train"].get(qid, {})
            if did in allowed_corpus and did not in test_gold_docs
        ]
        if not pos_ids:
            continue

        known_pos = all_known_pos_by_q.get(qid, set())
        bm25_hits = bm25.search_one(q_item.text, top_k=50)
        pos_bm25_max = max((bm25_hits.get(pid, 0.0) for pid in pos_ids), default=0.0)

        hard_negs: list[str] = []
        for rank_idx, (cand_id, cand_score) in enumerate(bm25_hits.items()):
            if cand_id in known_pos or cand_id in test_gold_docs:
                continue
            if rank_idx < 3 and pos_bm25_max > 0.0 and cand_score >= fn_score_ratio * pos_bm25_max:
                continue
            hard_negs.append(cand_id)
            if len(hard_negs) >= negatives_per_pos * 2:
                break

        while len(hard_negs) < negatives_per_pos:
            cand = rng.choice(allowed_doc_ids)
            if cand not in known_pos and cand not in test_gold_docs and cand not in hard_negs:
                hard_negs.append(cand)

        pos_id = rng.choice(pos_ids)
        for neg_id in hard_negs[:negatives_per_pos]:
            triplets.append(
                MinedTriplet(
                    query_id=qid,
                    query_text=q_item.text,
                    pos_doc_id=pos_id,
                    pos_text=allowed_corpus[pos_id][:1400],
                    neg_doc_id=neg_id,
                    neg_text=allowed_corpus[neg_id][:1400],
                )
            )
        used_queries += 1

    return triplets


def build_dense_hard_negatives(
    bundle: DatasetBundle,
    miner_spec: DenseModelSpec,
    *,
    emb_cache_dir: Path = Path("data/processed/embeddings"),
    max_queries: int = 3500,
    n_hard: int = 2,
    n_random: int = 1,
    skip_top_n: int = 5,
    seed: int = 42,
) -> tuple[list[MinedTriplet], list[MinedGroup]]:
    """Mine hard negatives using cached dense embeddings (ranks skip_top_n..45) + random negatives.

    Skipping the top-``skip_top_n`` non-positive dense hits filters false negatives in sparse-qrel
    corpora like FiQA, while avoiding the lexical-shortcut collapse observed with BM25-only mining.
    """
    rng = random.Random(seed)
    test_qids = set(bundle.queries["test"].keys())
    dev_qids = set(bundle.queries["dev"].keys())
    blocked_qtexts = {
        " ".join(q.text.lower().split())
        for sp in ("dev", "test")
        for q in bundle.queries[sp].values()
    }
    test_gold_docs = {did for rels in bundle.qrels["test"].values() for did in rels}
    all_known_pos_by_q = {
        qid: set(rels.keys())
        for sp in ("train", "dev", "test")
        for qid, rels in bundle.qrels[sp].items()
    }

    folder = emb_cache_dir / bundle.name
    doc_embs = np.load(folder / f"{miner_spec.key}.npy")
    meta = json.loads((folder / f"{miner_spec.key}_meta.json").read_text(encoding="utf-8"))
    all_doc_ids: list[str] = meta["doc_ids"]

    allowed_idx = [i for i, d in enumerate(all_doc_ids) if d not in test_gold_docs and d in bundle.corpus]
    allowed_ids = [all_doc_ids[i] for i in allowed_idx]
    allowed_embs = doc_embs[allowed_idx]
    allowed_set = set(allowed_ids)

    train_qids = sorted(
        qid
        for qid in bundle.queries["train"]
        if qid not in test_qids
        and qid not in dev_qids
        and " ".join(bundle.queries["train"][qid].text.lower().split()) not in blocked_qtexts
    )
    rng.shuffle(train_qids)
    train_qids = train_qids[:max_queries]

    retriever = DenseRetriever(miner_spec, batch_size=256)
    q_embs = retriever.encode_texts(
        [bundle.queries["train"][qid].text for qid in train_qids], is_query=True
    )
    retriever.release_gpu()

    triplets: list[MinedTriplet] = []
    groups: list[MinedGroup] = []
    pool_k = min(50, len(allowed_ids))

    for qi, qid in enumerate(train_qids):
        pos_ids = [did for did in bundle.qrels["train"].get(qid, {}) if did in allowed_set]
        if not pos_ids:
            continue
        known_pos = all_known_pos_by_q.get(qid, set())
        scores = allowed_embs @ q_embs[qi]
        top_idx = np.argpartition(scores, -pool_k)[-pool_k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        # Take hard negatives strictly below top skip_top_n band to avoid false negatives
        hard_pool = [
            allowed_ids[i]
            for i in top_idx[skip_top_n:]
            if allowed_ids[i] not in known_pos and allowed_ids[i] not in test_gold_docs
        ]
        chosen_negs = hard_pool[:n_hard]
        while len(chosen_negs) < n_hard + n_random:
            cand = rng.choice(allowed_ids)
            if cand not in known_pos and cand not in test_gold_docs and cand not in chosen_negs:
                chosen_negs.append(cand)

        qtext = bundle.queries["train"][qid].text
        pid = rng.choice(pos_ids)
        pos_text = bundle.corpus[pid].full_text[:1200]
        neg_texts = tuple(bundle.corpus[nid].full_text[:1200] for nid in chosen_negs)

        groups.append(
            MinedGroup(
                query_id=qid,
                query_text=qtext,
                pos_doc_id=pid,
                pos_text=pos_text,
                neg_doc_ids=tuple(chosen_negs),
                neg_texts=neg_texts,
            )
        )
        # Use 1 hard negative per positive for contrastive bi-encoder MNRL (plus in-batch negatives)
        triplets.append(
            MinedTriplet(
                query_id=qid,
                query_text=qtext,
                pos_doc_id=pid,
                pos_text=pos_text,
                neg_doc_id=chosen_negs[0],
                neg_text=neg_texts[0],
            )
        )

    return triplets, groups


def assert_zero_leakage(
    triplets: list[MinedTriplet],
    bundle: DatasetBundle,
    groups: list[MinedGroup] | None = None,
) -> None:
    """Strict runtime & unit-test assertion guaranteeing zero train/test leakage."""
    test_qids = set(bundle.queries["test"].keys())
    dev_qids = set(bundle.queries["dev"].keys())
    test_qtexts = {" ".join(q.text.lower().split()) for q in bundle.queries["test"].values()}
    test_gold_docs = {did for rels in bundle.qrels["test"].values() for did in rels}

    for tr in triplets:
        assert tr.query_id not in test_qids, f"Leakage: test query ID {tr.query_id} in training!"
        assert tr.query_id not in dev_qids, f"Leakage: dev query ID {tr.query_id} in training!"
        assert " ".join(tr.query_text.lower().split()) not in test_qtexts, (
            f"Leakage: test query text in training ({tr.query_id})!"
        )
        assert tr.pos_doc_id not in test_gold_docs, (
            f"Leakage: test gold doc {tr.pos_doc_id} used as training positive!"
        )
        assert tr.neg_doc_id not in test_gold_docs, (
            f"Leakage: test gold doc {tr.neg_doc_id} used as training negative!"
        )

    if groups is not None:
        for grp in groups:
            assert grp.query_id not in test_qids
            assert grp.query_id not in dev_qids
            assert grp.pos_doc_id not in test_gold_docs
            for nid in grp.neg_doc_ids:
                assert nid not in test_gold_docs
