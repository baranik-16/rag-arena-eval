"""Faithfulness / groundedness judges: local NLI cross-encoder, lexical baseline, optional LLM."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/processed/hf_cache").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from ragarena.llm.provider import CachedLLMClient
from ragarena.retrieval.bm25 import tokenize_text
from ragarena.utils.config import load_config

_CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ClaimVerdict:
    """Single atomic claim scored for support against retrieved context."""

    claim: str
    entailment_score: float
    contradiction_score: float
    supported: bool


@dataclass(frozen=True)
class FaithfulnessResult:
    """Aggregate faithfulness / trust-heat result for an answer."""

    faithfulness_score: float  # Continuous mean entailment score in [0, 1] (trust heat)
    supported_fraction: float  # Fraction of claims marked supported
    claims: list[ClaimVerdict]


def split_claims(answer: str) -> list[str]:
    """Split an answer into clean sentence-level claims."""
    clean = answer.strip()
    if not clean:
        return []
    parts = [p.strip() for p in _CLAIM_SPLIT_RE.split(clean) if len(p.strip()) >= 4]
    return parts if parts else [clean]


class LexicalOverlapJudge:
    """Simple token-recall baseline judge (expected to fail on entity/negation perturbations)."""

    name = "lexical_overlap_baseline"

    def score_claim_pairs(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        scores = np.zeros(len(premises), dtype=np.float32)
        for i, (prem, hyp) in enumerate(zip(premises, hypotheses, strict=True)):
            p_toks = set(tokenize_text(prem, remove_stopwords=True, min_len=2))
            h_toks = tokenize_text(hyp, remove_stopwords=True, min_len=2)
            if not h_toks:
                scores[i] = 0.0
            else:
                hits = sum(1 for t in h_toks if t in p_toks)
                scores[i] = hits / len(h_toks)
        return scores


class NLIFaithfulnessJudge:
    """Local NLI cross-encoder faithfulness judge (cross-encoder/nli-deberta-v3-small).

    Dynamically reads ``model.config.id2label`` to identify entailment and contradiction logits
    and computes softmax probabilities without hard-coding label order.
    """

    name = "nli_deberta_v3_small"

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        *,
        batch_size: int = 64,
        max_length: int = 512,
        support_threshold: float = 0.50,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.support_threshold = support_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._tokenizer = None
        self._model = None
        self._ent_idx: int = 1
        self._con_idx: int = 0

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=True
            )
            id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
            for idx, lbl in id2label.items():
                if "entail" in lbl:
                    self._ent_idx = idx
                elif "contra" in lbl:
                    self._con_idx = idx
            model.to(self.device)
            if self.device.type == "cuda":
                model.half()
            model.eval()
            self._model = model
        return self._tokenizer, self._model

    def _select_candidate_sentences(
        self, premise: str, hypothesis: str, top_n: int = 2
    ) -> list[str]:
        """SummaC-ZS (Laban et al., 2022): split multi-sentence premise into sentences.

        MNLI-trained NLI models collapse to 'neutral' on long multi-sentence paragraphs;
        scoring the top-N most relevant premise sentences (and 2-sentence windows) recovers
        calibrated entailment/contradiction probabilities.
        """
        sents = [s.strip() for s in _CLAIM_SPLIT_RE.split(premise.strip()) if len(s.strip()) >= 10]
        if not sents:
            return [premise[:500]]
        if len(sents) <= top_n:
            return sents
        h_toks = set(tokenize_text(hypothesis, remove_stopwords=True, min_len=2))
        if not h_toks:
            return sents[:top_n]
        scored = []
        for idx, s in enumerate(sents):
            s_toks = set(tokenize_text(s, remove_stopwords=True, min_len=2))
            ov = len(h_toks & s_toks) / max(1, len(h_toks))
            scored.append((ov, idx, s))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [t[2] for t in scored[:top_n]]

    @torch.no_grad()
    def _raw_nli_probs(
        self, premises: Sequence[str], hypotheses: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        tokenizer, model = self._load()
        n = len(premises)
        ent_probs = np.zeros(n, dtype=np.float32)
        con_probs = np.zeros(n, dtype=np.float32)

        for i in range(0, n, self.batch_size):
            b_p = [p[:600] for p in premises[i : i + self.batch_size]]
            b_h = [h[:400] for h in hypotheses[i : i + self.batch_size]]
            enc = tokenizer(
                b_p,
                b_h,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            ent_probs[i : i + len(b_p)] = probs[:, self._ent_idx]
            con_probs[i : i + len(b_p)] = probs[:, self._con_idx]

        return ent_probs, con_probs

    def score_nli_pairs(
        self, premises: Sequence[str], hypotheses: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """SummaC-ZS sentence-level NLI scoring for (premise_passage, hypothesis_claim) pairs."""
        flat_p: list[str] = []
        flat_h: list[str] = []
        slices: list[tuple[int, int]] = []

        for prem, hyp in zip(premises, hypotheses, strict=True):
            s = len(flat_p)
            cands = self._select_candidate_sentences(prem, hyp, top_n=2)
            for c in cands:
                flat_p.append(c)
                flat_h.append(hyp)
            slices.append((s, len(flat_p)))

        if not flat_p:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

        raw_ent, raw_con = self._raw_nli_probs(flat_p, flat_h)
        out_ent = np.zeros(len(premises), dtype=np.float32)
        out_con = np.zeros(len(premises), dtype=np.float32)
        for idx, (s, e) in enumerate(slices):
            if s == e:
                continue
            best_i = s + int(np.argmax(raw_ent[s:e]))
            out_ent[idx] = raw_ent[best_i]
            out_con[idx] = raw_con[best_i]
        return out_ent, out_con

    def score_claim_pairs(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        """Continuous groundedness score in [0, 1] combining entailment vs contradiction."""
        ent, con = self.score_nli_pairs(premises, hypotheses)
        # P(entail) / (P(entail) + P(contra) + eps) or raw entailment; use calibrated P(entail) * (1 - P(contra))
        return np.clip(ent * (1.0 - con), 0.0, 1.0)

    def evaluate_answers(
        self,
        answers: Sequence[str],
        contexts_per_answer: Sequence[Sequence[str]],
    ) -> list[FaithfulnessResult]:
        """Evaluate claim-level faithfulness across a batch of answers and their retrieved passages."""
        flat_prems: list[str] = []
        flat_hyps: list[str] = []
        claim_index_map: list[tuple[int, int, int]] = []  # (ans_i, claim_i, n_passages)
        claims_per_ans: list[list[str]] = []

        for ans_i, (ans, ctxs) in enumerate(zip(answers, contexts_per_answer, strict=True)):
            claims = split_claims(ans)
            claims_per_ans.append(claims)
            usable_ctxs = [c for c in ctxs if c.strip()][:5]
            for cl_i, cl in enumerate(claims):
                for ctx in usable_ctxs:
                    flat_prems.append(ctx)
                    flat_hyps.append(cl)
                claim_index_map.append((ans_i, cl_i, len(usable_ctxs)))

        ent_all, con_all = self.score_nli_pairs(flat_prems, flat_hyps) if flat_prems else (np.empty(0), np.empty(0))

        verdicts_by_ans: list[list[ClaimVerdict]] = [[] for _ in range(len(answers))]
        offset = 0
        for ans_i, cl_i, n_ctx in claim_index_map:
            claim_txt = claims_per_ans[ans_i][cl_i]
            if n_ctx == 0:
                verdicts_by_ans[ans_i].append(ClaimVerdict(claim_txt, 0.0, 0.0, False))
                continue
            e_slice = ent_all[offset : offset + n_ctx]
            c_slice = con_all[offset : offset + n_ctx]
            offset += n_ctx
            best_pos = int(np.argmax(e_slice))
            best_ent = float(e_slice[best_pos])
            best_con = float(c_slice[best_pos])
            supported = bool(best_ent >= self.support_threshold and best_ent > best_con)
            verdicts_by_ans[ans_i].append(
                ClaimVerdict(
                    claim=claim_txt,
                    entailment_score=round(best_ent, 4),
                    contradiction_score=round(best_con, 4),
                    supported=supported,
                )
            )

        results: list[FaithfulnessResult] = []
        for verdicts in verdicts_by_ans:
            if not verdicts:
                results.append(FaithfulnessResult(0.0, 0.0, []))
                continue
            mean_ent = float(np.mean([v.entailment_score for v in verdicts]))
            sup_frac = float(np.mean([1.0 if v.supported else 0.0 for v in verdicts]))
            results.append(
                FaithfulnessResult(
                    faithfulness_score=round(mean_ent, 4),
                    supported_fraction=round(sup_frac, 4),
                    claims=verdicts,
                )
            )
        return results

    def release_gpu(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class GeminiFaithfulnessJudge:
    """Optional cached Gemini LLM-as-a-judge for faithfulness."""

    name = "gemini_llm_judge"

    def __init__(
        self,
        llm_client: CachedLLMClient,
        prompt_path: Path = Path("configs/prompts/faithfulness_judge_v1.yaml"),
    ) -> None:
        self.client = llm_client
        self.prompt_cfg = load_config(prompt_path)

    def score_claim_pairs(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        scores = np.zeros(len(premises), dtype=np.float32)
        for i, (prem, hyp) in enumerate(zip(premises, hypotheses, strict=True)):
            prompt = str(self.prompt_cfg["template"]).format(context=prem[:1800], claim=hyp[:500])
            resp = self.client.generate(
                prompt,
                system_instruction=str(self.prompt_cfg["system_instruction"]),
                temperature=0.0,
                max_output_tokens=120,
            )
            try:
                m = re.search(r"\{.*\}", resp.text, re.DOTALL)
                parsed = json.loads(m.group(0)) if m else {}
                scores[i] = float(parsed.get("score", 1.0 if parsed.get("supported") else 0.0))
            except Exception:  # noqa: BLE001
                scores[i] = 1.0 if "true" in resp.text.lower() else 0.0
        return np.clip(scores, 0.0, 1.0)
