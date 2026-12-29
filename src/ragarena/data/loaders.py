"""Unified dataset loaders for BEIR (SciFact, FiQA, NFCorpus), HotpotQA, and Qasper."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RAW_ROOT = Path("data/raw")
PROCESSED_ROOT = Path("data/processed")

DATASET_LICENCES: dict[str, dict[str, Any]] = {
    "scifact": {
        "display_name": "BEIR SciFact",
        "domain": "Biomedical / Scientific Claims",
        "licence": "CC BY-NC 2.0 (Wadden et al., 2020; BEIR wrapper Apache-2.0)",
        "allow_text_redistribution": False,
        "official_url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "citation": "Wadden et al. (2020); Thakur et al. (2021)",
    },
    "fiqa": {
        "display_name": "BEIR FiQA-2018",
        "domain": "Personal Finance QA",
        "licence": "FiQA-2018 / mixed StackExchange source terms (verify per BEIR)",
        "allow_text_redistribution": False,
        "official_url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
        "citation": "Maia et al. (2018); Thakur et al. (2021)",
    },
    "nfcorpus": {
        "display_name": "BEIR NFCorpus",
        "domain": "Nutrition / Medical IR",
        "licence": "Academic research only (NutritionFacts.org / PubMed, Boteva et al., 2016)",
        "allow_text_redistribution": False,
        "official_url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
        "citation": "Boteva et al. (2016); Thakur et al. (2021)",
    },
    "hotpotqa": {
        "display_name": "HotpotQA (Distractor)",
        "domain": "Wikipedia Multi-Hop QA",
        "licence": "CC BY-SA 4.0 (Yang et al., 2018)",
        "allow_text_redistribution": True,
        "official_url": "https://hotpotqa.github.io/",
        "citation": "Yang et al. (2018)",
    },
    "qasper": {
        "display_name": "Qasper v0.3",
        "domain": "Full-Text NLP Papers",
        "licence": "CC BY 4.0 (Dasigi et al., 2021)",
        "allow_text_redistribution": True,
        "official_url": "https://allenai.org/data/qasper",
        "citation": "Dasigi et al. (2021)",
    },
}


@dataclass
class Document:
    """Single retrievable unit (abstract, passage, paragraph, or full paper)."""

    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        if self.title and not self.text.startswith(self.title):
            return f"{self.title}\n{self.text}".strip()
        return self.text


@dataclass
class QueryItem:
    """Single query with optional QA answer and gold evidence spans."""

    query_id: str
    text: str
    split: str
    answers: list[str] = field(default_factory=list)
    answer_type: str | None = None
    evidence_spans: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetBundle:
    """Standardized dataset container used across every RAG Arena phase."""

    name: str
    corpus: dict[str, Document]
    queries: dict[str, dict[str, QueryItem]]  # split -> {qid: QueryItem}
    qrels: dict[str, dict[str, dict[str, int]]]  # split -> {qid: {doc_id: relevance}}
    licence_info: dict[str, Any]
    notes: str = ""

    @property
    def allow_text_redistribution(self) -> bool:
        return bool(self.licence_info.get("allow_text_redistribution", False))


def _load_qrels_tsv(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is None:
            return qrels
        # Check if first row is header or data
        if header[0] != "query-id" and len(header) >= 3:
            try:
                score = int(float(header[2]))
                if score > 0:
                    qrels.setdefault(header[0], {})[header[1]] = score
            except ValueError:
                pass
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, raw_score = row[0], row[1], row[2]
            score = int(float(raw_score))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return qrels


def load_beir_dataset(
    name: str,
    raw_root: Path = RAW_ROOT,
    seed: int = 42,
    dev_fraction_if_missing: float = 0.15,
) -> DatasetBundle:
    """Load a BEIR dataset (scifact, fiqa, nfcorpus) with deterministic dev carving if absent."""
    ds_dir = raw_root / name
    corpus_path = ds_dir / "corpus.jsonl"
    queries_path = ds_dir / "queries.jsonl"
    qrels_dir = ds_dir / "qrels"

    if not corpus_path.exists():
        raise FileNotFoundError(f"Missing BEIR corpus file: {corpus_path}")

    corpus: dict[str, Document] = {}
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            doc_id = str(row["_id"])
            corpus[doc_id] = Document(
                doc_id=doc_id,
                title=str(row.get("title", "") or ""),
                text=str(row.get("text", "") or ""),
                metadata=row.get("metadata", {}) or {},
            )

    all_queries: dict[str, str] = {}
    with queries_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            all_queries[str(row["_id"])] = str(row.get("text", "") or "")

    raw_qrels: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("train", "dev", "test"):
        p = qrels_dir / f"{split}.tsv"
        if p.exists():
            raw_qrels[split] = _load_qrels_tsv(p)

    notes = ""
    if "dev" not in raw_qrels and "train" in raw_qrels:
        # Deterministically carve dev split from train (zero overlap with train or test)
        train_qids = sorted(raw_qrels["train"].keys())
        rng = random.Random(seed)
        rng.shuffle(train_qids)
        n_dev = max(1, int(round(len(train_qids) * dev_fraction_if_missing)))
        dev_set = set(train_qids[:n_dev])
        new_train: dict[str, dict[str, int]] = {}
        new_dev: dict[str, dict[str, int]] = {}
        for qid in sorted(raw_qrels["train"].keys()):
            if qid in dev_set:
                new_dev[qid] = raw_qrels["train"][qid]
            else:
                new_train[qid] = raw_qrels["train"][qid]
        raw_qrels["train"] = new_train
        raw_qrels["dev"] = new_dev
        notes = (
            f"Official BEIR {name} has no dev.tsv; carved {len(new_dev)} queries "
            f"({dev_fraction_if_missing:.0%}, seed={seed}) from train for dev tuning."
        )

    queries: dict[str, dict[str, QueryItem]] = {}
    filtered_qrels: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("train", "dev", "test"):
        split_qrels = raw_qrels.get(split, {})
        split_queries: dict[str, QueryItem] = {}
        clean_qrels: dict[str, dict[str, int]] = {}
        for qid, rels in split_qrels.items():
            if qid not in all_queries:
                continue
            valid_rels = {did: sc for did, sc in rels.items() if did in corpus and sc > 0}
            if not valid_rels:
                continue
            split_queries[qid] = QueryItem(query_id=qid, text=all_queries[qid], split=split)
            clean_qrels[qid] = valid_rels
        queries[split] = split_queries
        filtered_qrels[split] = clean_qrels

    return DatasetBundle(
        name=name,
        corpus=corpus,
        queries=queries,
        qrels=filtered_qrels,
        licence_info=DATASET_LICENCES[name],
        notes=notes,
    )


def _para_id(title: str, text: str) -> str:
    digest = hashlib.sha1(f"{title}\x1f{text}".encode()).hexdigest()[:12]
    return f"hp_{digest}"


def load_hotpotqa_dataset(
    raw_root: Path = RAW_ROOT,
    seed: int = 42,
    n_train_questions: int = 2000,
    n_dev_total_questions: int = 2000,
    use_cache: bool = True,
) -> DatasetBundle:
    """Load HotpotQA distractor setting as a paragraph-level multi-hop RAG benchmark.

    Splits:
    - train: sampled from hotpot_train_v1.1.json (for fine-tuning & router training)
    - dev & test: 50/50 stratified split (by question type) of sampled hotpot_dev_distractor_v1.json
    """
    cache_path = (
        PROCESSED_ROOT / f"hotpotqa_bundle_s{seed}_t{n_train_questions}_d{n_dev_total_questions}.pkl"
    )
    if use_cache and raw_root == RAW_ROOT and cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)  # noqa: S301

    ds_dir = raw_root / "hotpotqa"
    dev_path = ds_dir / "hotpot_dev_distractor_v1.json"
    train_path = ds_dir / "hotpot_train_v1.1.json"
    if not dev_path.exists() or not train_path.exists():
        raise FileNotFoundError(f"Missing HotpotQA files in {ds_dir}")

    dev_raw: list[dict[str, Any]] = json.loads(dev_path.read_text(encoding="utf-8"))
    train_raw: list[dict[str, Any]] = json.loads(train_path.read_text(encoding="utf-8"))

    rng = random.Random(seed)

    # Stratified split of dev_distractor by question type (bridge vs comparison)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in dev_raw:
        by_type.setdefault(str(item.get("type", "bridge")), []).append(item)

    dev_sample: list[dict[str, Any]] = []
    test_sample: list[dict[str, Any]] = []
    total_dev_avail = len(dev_raw)
    target_total = min(n_dev_total_questions, total_dev_avail)

    for qtype in sorted(by_type.keys()):
        bucket = list(by_type[qtype])
        rng.shuffle(bucket)
        alloc = int(round(target_total * (len(bucket) / total_dev_avail)))
        selected = bucket[:alloc]
        half = len(selected) // 2
        dev_sample.extend(selected[:half])
        test_sample.extend(selected[half : 2 * half])

    # Sample train questions disjoint from dev/test IDs
    dev_test_ids = {str(x["_id"]) for x in dev_sample} | {str(x["_id"]) for x in test_sample}
    train_candidates = [x for x in train_raw if str(x["_id"]) not in dev_test_ids]
    rng.shuffle(train_candidates)
    train_sample = train_candidates[: min(n_train_questions, len(train_candidates))]

    corpus: dict[str, Document] = {}
    queries: dict[str, dict[str, QueryItem]] = {"train": {}, "dev": {}, "test": {}}
    qrels: dict[str, dict[str, dict[str, int]]] = {"train": {}, "dev": {}, "test": {}}

    def _ingest(split: str, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            qid = str(row["_id"])
            support_titles = {str(sf[0]) for sf in row.get("supporting_facts", [])}
            gold_doc_ids: dict[str, int] = {}
            distractor_doc_ids: list[str] = []

            for ctx in row.get("context", []):
                title = str(ctx[0])
                sentences = [str(s).strip() for s in ctx[1] if str(s).strip()]
                para_text = " ".join(sentences)
                if not para_text:
                    continue
                did = _para_id(title, para_text)
                if did not in corpus:
                    corpus[did] = Document(
                        doc_id=did,
                        title=title,
                        text=para_text,
                        metadata={"source": "hotpotqa", "n_sentences": len(sentences)},
                    )
                if title in support_titles:
                    gold_doc_ids[did] = 1
                else:
                    distractor_doc_ids.append(did)

            if not gold_doc_ids:
                continue

            ans = str(row.get("answer", "") or "").strip()
            queries[split][qid] = QueryItem(
                query_id=qid,
                text=str(row["question"]).strip(),
                split=split,
                answers=[ans] if ans else [],
                answer_type=str(row.get("type", "bridge")),
                metadata={
                    "level": str(row.get("level", "")),
                    "question_type": str(row.get("type", "")),
                    "support_titles": sorted(support_titles),
                    "distractor_doc_ids": distractor_doc_ids,
                },
            )
            qrels[split][qid] = gold_doc_ids

    _ingest("train", train_sample)
    _ingest("dev", dev_sample)
    _ingest("test", test_sample)

    notes = (
        f"Paragraph corpus built from union of context paragraphs of {len(train_sample)} train, "
        f"{len(dev_sample)} dev, and {len(test_sample)} test questions (seed={seed}); "
        f"dev/test stratified 50/50 from official hotpot_dev_distractor_v1.json."
    )
    bundle = DatasetBundle(
        name="hotpotqa",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        licence_info=DATASET_LICENCES["hotpotqa"],
        notes=notes,
    )
    if use_cache and raw_root == RAW_ROOT:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(bundle, fh)
    return bundle


def _extract_qasper_answer(ans_obj: dict[str, Any]) -> tuple[str, str]:
    """Return (answer_text, answer_type) from a Qasper annotation object."""
    if ans_obj.get("unanswerable"):
        return "", "unanswerable"
    if ans_obj.get("yes_no") is True:
        return "yes", "yes_no"
    if ans_obj.get("yes_no") is False:
        return "no", "yes_no"
    spans = [str(s).strip() for s in ans_obj.get("extractive_spans", []) if str(s).strip()]
    if spans:
        return " ".join(spans), "extractive"
    free = str(ans_obj.get("free_form_answer", "") or "").strip()
    if free:
        return free, "abstractive"
    return "", "empty"


def load_qasper_dataset(raw_root: Path = RAW_ROOT) -> DatasetBundle:
    """Load official Qasper v0.3 train/dev/test full-text NLP papers with evidence span offsets."""
    ds_dir = raw_root / "qasper"
    split_files = {
        "train": ds_dir / "qasper-train-v0.3.json",
        "dev": ds_dir / "qasper-dev-v0.3.json",
        "test": ds_dir / "qasper-test-v0.3.json",
    }
    for sp, fp in split_files.items():
        if not fp.exists():
            raise FileNotFoundError(f"Missing Qasper {sp} file: {fp}")

    corpus: dict[str, Document] = {}
    queries: dict[str, dict[str, QueryItem]] = {"train": {}, "dev": {}, "test": {}}
    qrels: dict[str, dict[str, dict[str, int]]] = {"train": {}, "dev": {}, "test": {}}

    for split, fp in split_files.items():
        raw_papers: dict[str, Any] = json.loads(fp.read_text(encoding="utf-8"))
        for paper_id, paper in raw_papers.items():
            title = str(paper.get("title", "") or "").strip()
            abstract = str(paper.get("abstract", "") or "").strip()
            sections_meta: list[dict[str, Any]] = []
            parts: list[str] = []
            cursor = 0

            blocks_to_add: list[tuple[str, str]] = []
            if abstract:
                blocks_to_add.append(("Abstract", abstract))

            for sec in paper.get("full_text", []):
                sec_name = str(sec.get("section_name", "") or "Section").strip()
                paras = [str(p).strip() for p in sec.get("paragraphs", []) if str(p).strip()]
                for p in paras:
                    blocks_to_add.append((sec_name, p))

            for sec_name, text in blocks_to_add:
                clean = text.strip()
                if not clean:
                    continue
                if parts:
                    parts.append("\n\n")
                    cursor += 2
                start = cursor
                parts.append(clean)
                cursor += len(clean)
                sections_meta.append(
                    {"section": sec_name, "start_char": start, "end_char": cursor}
                )

            full_body = "".join(parts)
            if not full_body:
                continue

            doc_id = f"qasper_{paper_id}"
            corpus[doc_id] = Document(
                doc_id=doc_id,
                title=title,
                text=full_body,
                metadata={
                    "paper_id": str(paper_id),
                    "split": split,
                    "n_sections": len(paper.get("full_text", [])),
                    "blocks": sections_meta,
                },
            )

            for qa in paper.get("qas", []):
                qid = f"{paper_id}__{qa['question_id']}"
                q_text = str(qa.get("question", "") or "").strip()
                if not q_text:
                    continue

                ans_texts: list[str] = []
                ans_types: list[str] = []
                evidence_spans: list[dict[str, Any]] = []
                seen_ev: set[str] = set()

                for ann in qa.get("answers", []):
                    ans_obj = ann.get("answer", {}) or {}
                    a_text, a_type = _extract_qasper_answer(ans_obj)
                    if a_text:
                        ans_texts.append(a_text)
                    ans_types.append(a_type)

                    raw_evs = list(ans_obj.get("evidence", []) or []) + list(
                        ans_obj.get("highlighted_evidence", []) or []
                    )
                    for ev in raw_evs:
                        ev_clean = str(ev).strip()
                        if not ev_clean or ev_clean.startswith("FLOAT SELECTED:") or ev_clean in seen_ev:
                            continue
                        seen_ev.add(ev_clean)
                        pos = full_body.find(ev_clean)
                        if pos >= 0:
                            evidence_spans.append(
                                {
                                    "doc_id": doc_id,
                                    "start_char": pos,
                                    "end_char": pos + len(ev_clean),
                                    "rel_pos": round(pos / max(1, len(full_body)), 4),
                                    "text": ev_clean,
                                }
                            )

                # Keep answerable questions with paper-level relevance; record spans when matched
                primary_type = ans_types[0] if ans_types else "unknown"
                if all(t == "unanswerable" for t in ans_types) and not ans_texts:
                    continue

                queries[split][qid] = QueryItem(
                    query_id=qid,
                    text=q_text,
                    split=split,
                    answers=ans_texts,
                    answer_type=primary_type,
                    evidence_spans=evidence_spans,
                    metadata={"paper_id": str(paper_id), "doc_id": doc_id},
                )
                qrels[split][qid] = {doc_id: 1}

    return DatasetBundle(
        name="qasper",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        licence_info=DATASET_LICENCES["qasper"],
        notes="Official Qasper v0.3 train/dev/test papers preserved with zero cross-split paper overlap.",
    )


def load_dataset(name: str, raw_root: Path = RAW_ROOT, seed: int = 42) -> DatasetBundle:
    """Dispatch loader by dataset key."""
    if name in ("scifact", "fiqa", "nfcorpus"):
        return load_beir_dataset(name, raw_root=raw_root, seed=seed)
    if name == "hotpotqa":
        return load_hotpotqa_dataset(raw_root=raw_root, seed=seed)
    if name == "qasper":
        return load_qasper_dataset(raw_root=raw_root)
    raise ValueError(f"Unknown dataset: {name}")
