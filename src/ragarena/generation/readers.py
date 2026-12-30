"""Local extractive QA reader (RoBERTa-SQuAD2) and optional cached Gemini generative reader."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/processed/hf_cache").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from ragarena.llm.provider import CachedLLMClient
from ragarena.utils.config import load_config

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


@dataclass(frozen=True)
class ReaderOutput:
    """Normalized answer produced by either an extractive or generative RAG reader."""

    answer: str
    supporting_statement: str
    cited_doc_ids: list[str]
    confidence: float
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def _enclosing_sentence(context: str, start_char: int, end_char: int) -> str:
    """Extract the full sentence around an extractive answer span for NLI faithfulness scoring."""
    if not context:
        return ""
    s = max(0, start_char)
    e = min(len(context), max(s, end_char))
    # Expand left to sentence boundary
    left = max(context.rfind(". ", 0, s), context.rfind("? ", 0, s), context.rfind("! ", 0, s), context.rfind("\n", 0, s))
    sent_start = left + 2 if left >= 0 and context[left] != "\n" else (left + 1 if left >= 0 else 0)
    # Expand right to sentence boundary
    candidates = [pos for sep in (". ", "? ", "! ", "\n") if (pos := context.find(sep, e)) >= 0]
    sent_end = min(candidates) + 1 if candidates else len(context)
    return context[sent_start:sent_end].strip()


class ExtractiveQAReader:
    """Offline extractive QA reader using deepset/roberta-base-squad2 on GPU/CPU."""

    def __init__(
        self,
        model_name: str = "deepset/roberta-base-squad2",
        *,
        max_length: int = 384,
        max_answer_len: int = 32,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.max_answer_len = max_answer_len
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            model = AutoModelForQuestionAnswering.from_pretrained(
                self.model_name, local_files_only=True
            )
            model.to(self.device)
            if self.device.type == "cuda":
                model.half()
            model.eval()
            self._model = model
        return self._tokenizer, self._model

    @torch.no_grad()
    def answer_batch(
        self,
        questions: Sequence[str],
        contexts_per_q: Sequence[Sequence[tuple[str, str]]],
        *,
        batch_size: int = 64,
    ) -> list[ReaderOutput]:
        """Run batched span extraction over top-k passages per query and pick best span + citation."""
        tokenizer, model = self._load()
        t_start = time.perf_counter()

        flat_qs: list[str] = []
        flat_ctxs: list[str] = []
        flat_dids: list[str] = []
        q_slices: list[tuple[int, int]] = []

        for q, ctxs in zip(questions, contexts_per_q, strict=True):
            s = len(flat_qs)
            for did, txt in ctxs:
                flat_qs.append(q)
                flat_ctxs.append(txt[:2200])
                flat_dids.append(did)
            q_slices.append((s, len(flat_qs)))

        n_pairs = len(flat_qs)
        span_texts: list[str] = [""] * n_pairs
        span_scores: list[float] = [-1e9] * n_pairs
        span_stmts: list[str] = [""] * n_pairs

        for i in range(0, n_pairs, batch_size):
            b_qs = flat_qs[i : i + batch_size]
            b_ctxs = flat_ctxs[i : i + batch_size]
            enc = tokenizer(
                b_qs,
                b_ctxs,
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping").tolist()
            seq_ids_batch = [enc.sequence_ids(bi) for bi in range(len(b_qs))]
            enc_gpu = {k: v.to(self.device) for k, v in enc.items()}

            out = model(**enc_gpu)
            start_logits = out.start_logits.float().cpu()
            end_logits = out.end_logits.float().cpu()

            for bi in range(len(b_qs)):
                seq_ids = seq_ids_batch[bi]
                ctx_indices = [idx for idx, sid in enumerate(seq_ids) if sid == 1]
                if not ctx_indices:
                    continue
                c_start, c_end = ctx_indices[0], ctx_indices[-1]
                s_log = start_logits[bi]
                e_log = end_logits[bi]
                null_score = float(s_log[0] + e_log[0])

                # Pick top-5 start candidates inside context
                ctx_s = s_log[c_start : c_end + 1]
                top_k_s = min(5, len(ctx_s))
                cand_starts = torch.topk(ctx_s, k=top_k_s).indices.tolist()

                best_score = -1e9
                best_span = (0, 0)
                for rel_si in cand_starts:
                    si = c_start + rel_si
                    max_ei = min(c_end, si + self.max_answer_len)
                    sub_e = e_log[si : max_ei + 1]
                    rel_ei = int(torch.argmax(sub_e).item())
                    ei = si + rel_ei
                    sc = float(s_log[si] + e_log[ei]) - null_score
                    if sc > best_score:
                        best_score = sc
                        best_span = (si, ei)

                si, ei = best_span
                char_s = offsets[bi][si][0]
                char_e = offsets[bi][ei][1]
                ans = b_ctxs[bi][char_s:char_e].strip()
                span_texts[i + bi] = ans
                span_scores[i + bi] = best_score
                span_stmts[i + bi] = _enclosing_sentence(b_ctxs[bi], char_s, char_e) if ans else ""

        total_ms = (time.perf_counter() - t_start) * 1000.0
        avg_ms = total_ms / max(1, len(questions))

        outputs: list[ReaderOutput] = []
        for s, e in q_slices:
            if s == e:
                outputs.append(ReaderOutput("", "", [], 0.0, round(avg_ms, 2)))
                continue
            best_idx = max(range(s, e), key=lambda idx: span_scores[idx])
            ans = span_texts[best_idx]
            stmt = span_stmts[best_idx] or ans
            raw_sc = span_scores[best_idx]
            conf = float(1.0 / (1.0 + pow(2.718281828, -max(-15.0, min(15.0, raw_sc)))))
            cited = [flat_dids[best_idx]] if ans else []
            outputs.append(
                ReaderOutput(
                    answer=ans,
                    supporting_statement=stmt,
                    cited_doc_ids=cited,
                    confidence=round(conf, 4),
                    latency_ms=round(avg_ms, 2),
                )
            )
        return outputs

    def release_gpu(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class GeminiGenerativeReader:
    """Optional cached Gemini generative RAG reader using versioned YAML prompt templates."""

    def __init__(
        self,
        llm_client: CachedLLMClient,
        prompt_path: Path = Path("configs/prompts/rag_reader_v1.yaml"),
    ) -> None:
        self.client = llm_client
        self.prompt_cfg = load_config(prompt_path)

    def answer_one(self, question: str, contexts: Sequence[tuple[str, str]]) -> ReaderOutput:
        ctx_str = "\n\n".join(f"[{did}] {txt[:1000]}" for did, txt in contexts)
        prompt = str(self.prompt_cfg["template"]).format(context=ctx_str, question=question)
        resp = self.client.generate(
            prompt,
            system_instruction=str(self.prompt_cfg["system_instruction"]),
            temperature=0.0,
            max_output_tokens=200,
        )
        valid_ids = {did for did, _ in contexts}
        cited = [m for m in _CITATION_RE.findall(resp.text) if m in valid_ids]
        clean_ans = _CITATION_RE.sub("", resp.text).strip()
        return ReaderOutput(
            answer=clean_ans,
            supporting_statement=clean_ans,
            cited_doc_ids=list(dict.fromkeys(cited)),
            confidence=1.0 if clean_ans else 0.0,
            latency_ms=round(resp.latency_ms, 2),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cost_usd=resp.estimated_cost_usd,
        )
