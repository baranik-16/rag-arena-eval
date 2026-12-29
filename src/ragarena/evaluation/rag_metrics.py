"""From-scratch RAG evaluation metrics: context quality, answer EM/F1, and citation accuracy."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Mapping, Sequence

from ragarena.evaluation.retrieval_metrics import deduplicate_ranking

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD / HotpotQA standard answer normalization."""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    """1.0 if normalized prediction exactly matches any gold answer, else 0.0."""
    if not gold_answers:
        return 0.0
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(g) for g in gold_answers) else 0.0


def _single_token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Maximum token-level F1 score against a list of gold reference answers."""
    if not gold_answers:
        return 0.0
    return max(_single_token_f1(prediction, g) for g in gold_answers)


def context_precision_at_k(
    ranked_doc_ids: Sequence[str],
    qrel: Mapping[str, int | float],
    k: int = 5,
) -> float:
    """RAGAS-style Context Precision@k: weighted average precision of relevant contexts in top-k.

    Rewards placing relevant passages higher in the context window passed to the reader:
        CP@k = (1 / |hits in top-k|) * sum_{i=1..k} Precision@i * 1[d_i is relevant]
    Returns 0.0 if no relevant document is in the top-k context.
    """
    pos = {d for d, rel in qrel.items() if float(rel) > 0.0}
    if not pos or k <= 0:
        return 0.0
    top_k = deduplicate_ranking(ranked_doc_ids)[:k]
    hits = 0
    prec_sum = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        if doc_id in pos:
            hits += 1
            prec_sum += hits / idx
    return prec_sum / hits if hits > 0 else 0.0


def context_recall_at_k(
    ranked_doc_ids: Sequence[str],
    qrel: Mapping[str, int | float],
    k: int = 5,
) -> float:
    """Fraction of gold evidence documents present in the top-k reader context."""
    pos = {d for d, rel in qrel.items() if float(rel) > 0.0}
    if not pos or k <= 0:
        return 0.0
    top_k = set(deduplicate_ranking(ranked_doc_ids)[:k])
    return sum(1 for d in pos if d in top_k) / len(pos)


def citation_metrics(
    cited_doc_ids: Sequence[str],
    gold_doc_ids: Sequence[str],
) -> dict[str, float]:
    """Compute citation precision, recall, and F1 for a reader's cited passage IDs."""
    cited = set(cited_doc_ids)
    gold = set(gold_doc_ids)
    if not cited and not gold:
        return {"citation_precision": 1.0, "citation_recall": 1.0, "citation_f1": 1.0}
    if not cited or not gold:
        return {"citation_precision": 0.0, "citation_recall": 0.0, "citation_f1": 0.0}
    inter = len(cited & gold)
    prec = inter / len(cited)
    rec = inter / len(gold)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"citation_precision": prec, "citation_recall": rec, "citation_f1": f1}
