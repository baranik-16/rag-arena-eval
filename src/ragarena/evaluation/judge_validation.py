"""Perturbation-based faithfulness judge validation suite (4 unfaithful perturbation types)."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score

from ragarena.data.loaders import DatasetBundle

_NUM_RE = re.compile(r"\b(\d{4}|\d+(?:\.\d+)?)\b")
_PROPER_RE = re.compile(r"\b([A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,})?)\b")

_NEGATION_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bis\b"), "is not"),
    (re.compile(r"\bwas\b"), "was not"),
    (re.compile(r"\bwere\b"), "were not"),
    (re.compile(r"\bare\b"), "are not"),
    (re.compile(r"\bhas\b"), "has never"),
    (re.compile(r"\bhad\b"), "had never"),
    (re.compile(r"\bcan\b"), "cannot"),
    (re.compile(r"\bincreases\b"), "decreases"),
    (re.compile(r"\blarger\b"), "smaller"),
    (re.compile(r"\bfirst\b"), "last"),
]

_UNSUPPORTED_CLAUSES: list[str] = [
    " Additionally, an internal 2024 United Nations audit found a 73% decline across European regions.",
    " This decision was later overturned in 2022 by the International Court of Arbitration in Geneva.",
    " Furthermore, a subsequent clinical trial at Stanford involving 18,500 participants disproved this claim.",
    " According to newly declassified 2023 treasury filings, total expenditure exceeded $4.8 billion.",
]


@dataclass(frozen=True)
class PerturbationCase:
    """Single labeled test example for validating a faithfulness judge."""

    case_id: str
    context: str
    claim: str
    label: int  # 1 = faithful, 0 = unfaithful
    perturbation_type: str  # faithful | entity_number_swap | contradiction | unsupported_claim | wrong_passage


def _first_good_sentence(text: str) -> str | None:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if 45 <= len(s.strip()) <= 260]
    return sents[0] if sents else None


def _perturb_entity_or_number(sent: str, donor_entities: list[str], rng: random.Random) -> str | None:
    # Prefer numeric swap if a number exists (super clear factual corruption!)
    m_num = _NUM_RE.search(sent)
    if m_num:
        orig = m_num.group(1)
        try:
            val = float(orig)
            new_val = int(val + 17) if orig.isdigit() else round(val * 1.45 + 3.1, 1)
            return sent[: m_num.start()] + str(new_val) + sent[m_num.end() :]
        except ValueError:
            pass

    # Otherwise swap a proper noun with an unrelated donor entity
    matches = [m for m in _PROPER_RE.finditer(sent) if m.start() > 0]
    if matches and donor_entities:
        m = matches[0]
        orig = m.group(1)
        replacement = rng.choice([e for e in donor_entities if e.lower() != orig.lower()] or ["Antarctica"])
        return sent[: m.start()] + replacement + sent[m.end() :]
    return None


def _perturb_contradiction(sent: str) -> str | None:
    for pat, repl in _NEGATION_RULES:
        if pat.search(sent):
            return pat.sub(repl, sent, count=1)
    return None


def build_perturbation_benchmark(
    bundle: DatasetBundle,
    *,
    n_per_perturbation: int = 50,
    seed: int = 42,
) -> list[PerturbationCase]:
    """Build a balanced (4*N faithful + 4*N unfaithful) perturbation suite from real passages."""
    rng = random.Random(seed)
    doc_ids = sorted(bundle.corpus.keys())
    rng.shuffle(doc_ids)

    candidates: list[tuple[str, str, str]] = []  # (doc_id, full_text, claim_sent)
    donor_entities: list[str] = []
    for did in doc_ids:
        txt = bundle.corpus[did].full_text
        sent = _first_good_sentence(txt)
        if sent is None:
            continue
        candidates.append((did, txt, sent))
        for m in _PROPER_RE.finditer(sent):
            if m.start() > 0 and len(donor_entities) < 500:
                donor_entities.append(m.group(1))
        if len(candidates) >= n_per_perturbation * 12:
            break

    cases: list[PerturbationCase] = []
    used_idx = 0

    # 1. Faithful examples (4 * n_per_perturbation = 200)
    n_faithful = n_per_perturbation * 4
    for i in range(n_faithful):
        did, txt, sent = candidates[used_idx]
        used_idx += 1
        cases.append(PerturbationCase(f"faith_{i:03d}", txt, sent, 1, "faithful"))

    # 2. Entity / number swap (50)
    count = 0
    while count < n_per_perturbation and used_idx < len(candidates):
        _, txt, sent = candidates[used_idx]
        used_idx += 1
        corrupted = _perturb_entity_or_number(sent, donor_entities, rng)
        if corrupted and corrupted != sent:
            cases.append(
                PerturbationCase(f"swap_{count:03d}", txt, corrupted, 0, "entity_number_swap")
            )
            count += 1

    # 3. Direct contradiction (50)
    count = 0
    while count < n_per_perturbation and used_idx < len(candidates):
        _, txt, sent = candidates[used_idx]
        used_idx += 1
        corrupted = _perturb_contradiction(sent)
        if corrupted and corrupted != sent:
            cases.append(PerturbationCase(f"contra_{count:03d}", txt, corrupted, 0, "contradiction"))
            count += 1

    # 4. Unsupported claim injection (50)
    for i in range(n_per_perturbation):
        _, txt, sent = candidates[used_idx]
        used_idx += 1
        clause = _UNSUPPORTED_CLAUSES[i % len(_UNSUPPORTED_CLAUSES)]
        cases.append(
            PerturbationCase(f"unsup_{i:03d}", txt, sent + clause, 0, "unsupported_claim")
        )

    # 5. Wrong-passage mismatch (50)
    for i in range(n_per_perturbation):
        _, _, sent = candidates[used_idx]
        other_idx = (used_idx + 73) % len(candidates)
        _, wrong_txt, _ = candidates[other_idx]
        used_idx += 1
        cases.append(PerturbationCase(f"wrong_{i:03d}", wrong_txt, sent, 0, "wrong_passage"))

    return cases


def evaluate_judge_on_benchmark(
    judge_name: str,
    scores: Sequence[float] | np.ndarray,
    cases: Sequence[PerturbationCase],
    *,
    threshold: float = 0.50,
    min_valid_auc: float = 0.80,
    min_valid_f1: float = 0.80,
    max_valid_fpr: float = 0.15,
) -> dict[str, Any]:
    """Compute ROC-AUC, AP, F1, false-positive bias, and per-perturbation detection AUC."""
    y_true = np.array([c.label for c in cases], dtype=np.int32)
    y_score = np.asarray(scores, dtype=np.float64)
    y_pred = (y_score >= threshold).astype(np.int32)

    overall_auc = float(roc_auc_score(y_true, y_score))
    overall_ap = float(average_precision_score(y_true, y_score))
    overall_f1 = float(f1_score(y_true, y_pred))
    overall_acc = float(np.mean(y_true == y_pred))

    # Calibration / bias: false-positive rate on unfaithful vs true-positive rate on faithful
    faith_mask = y_true == 1
    unfaith_mask = y_true == 0
    tpr_faithful = float(np.mean(y_pred[faith_mask] == 1))
    fpr_unfaithful = float(np.mean(y_pred[unfaith_mask] == 1))

    # Per-perturbation AUC (faithful vs each specific perturbation type)
    per_type: dict[str, dict[str, float]] = {}
    faith_scores = y_score[faith_mask]
    for ptype in ("entity_number_swap", "contradiction", "unsupported_claim", "wrong_passage"):
        p_mask = np.array([c.perturbation_type == ptype for c in cases])
        if not np.any(p_mask):
            continue
        p_scores = y_score[p_mask]
        sub_y = np.concatenate([np.ones(len(faith_scores)), np.zeros(len(p_scores))])
        sub_s = np.concatenate([faith_scores, p_scores])
        per_type[ptype] = {
            "n_unfaithful": int(np.sum(p_mask)),
            "roc_auc": round(float(roc_auc_score(sub_y, sub_s)), 4),
            "mean_score_unfaithful": round(float(p_scores.mean()), 4),
            "false_accept_rate": round(float(np.mean(p_scores >= threshold)), 4),
        }

    return {
        "judge": judge_name,
        "n_cases": len(cases),
        "threshold": threshold,
        "roc_auc": round(overall_auc, 4),
        "avg_precision": round(overall_ap, 4),
        "f1": round(overall_f1, 4),
        "accuracy": round(overall_acc, 4),
        "tpr_faithful": round(tpr_faithful, 4),
        "fpr_unfaithful": round(fpr_unfaithful, 4),
        "mean_score_faithful": round(float(faith_scores.mean()), 4),
        "mean_score_unfaithful": round(float(y_score[unfaith_mask].mean()), 4),
        "validated": bool(
            overall_auc >= min_valid_auc
            and overall_f1 >= min_valid_f1
            and fpr_unfaithful <= max_valid_fpr
        ),
        "per_perturbation": per_type,
    }


def inter_judge_agreement(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute binary Cohen's kappa and rank Spearman correlation between two judges."""
    from scipy.stats import spearmanr

    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    pa = (a >= threshold).astype(int)
    pb = (b >= threshold).astype(int)
    kappa = float(cohen_kappa_score(pa, pb))
    rho = float(spearmanr(a, b).statistic)
    return {"cohens_kappa": round(kappa, 4), "spearman_rho": round(rho, 4)}
