"""Phase 7: Judge Validation (Perturbation Suite) + End-to-End RAG Evaluation.

Evaluates:
  1. Perturbation Judge Validation (400 labeled real cases across 4 perturbation types):
     - Local NLI cross-encoder (cross-encoder/nli-deberta-v3-small)
     - Lexical overlap baseline (demonstrates why naive overlap fails on swaps/contradictions)
     - Optional Gemini LLM-as-a-judge if GEMINI_API_KEY is set
  2. End-to-end RAG evaluation on fixed test samples (250 HotpotQA + 150 Qasper answerable)
     across 6 pipelines (lexical, dense, hybrid, reranked, fine-tuned/chunked, oracle gold context),
     computing Context Precision@5, Context Recall@5, EM, Token-F1, Citation F1, and Validated
     Faithfulness (with 95% bootstrap CIs).
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.data.loaders import load_dataset
from ragarena.evaluation import (
    bootstrap_ci,
    citation_metrics,
    context_precision_at_k,
    context_recall_at_k,
    exact_match,
    sort_run_scores,
    token_f1,
)
from ragarena.evaluation.faithfulness import (
    GeminiFaithfulnessJudge,
    LexicalOverlapJudge,
    NLIFaithfulnessJudge,
)
from ragarena.evaluation.judge_validation import (
    build_perturbation_benchmark,
    evaluate_judge_on_benchmark,
    inter_judge_agreement,
)
from ragarena.generation.readers import ExtractiveQAReader, GeminiGenerativeReader
from ragarena.llm.provider import CachedLLMClient, GeminiLLMProvider
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.phase7")

RUNS_DIR = Path("data/processed/runs")
GEN_DIR = Path("results/generation")
JUDGE_DIR = Path("results/judges")
FIGURES_DIR = Path("results/figures")


def _load_run(dataset: str, pipeline: str) -> dict[str, dict[str, float]]:
    return json.loads((RUNS_DIR / dataset / "test" / f"{pipeline}.json").read_text(encoding="utf-8"))


def _plot_judge_validation(reports: list[dict[str, Any]]) -> None:
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    ptypes = ["entity_number_swap", "contradiction", "unsupported_claim", "wrong_passage"]
    labels = ["Entity/Num\nSwap", "Direct\nContradiction", "Unsupported\nClaim", "Wrong\nPassage"]
    x = np.arange(len(ptypes))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    colors = ["#2563eb", "#94a3b8", "#10b981"]
    for idx, rep in enumerate(reports):
        aucs = [rep["per_perturbation"][p]["roc_auc"] for p in ptypes]
        offset = (idx - (len(reports) - 1) / 2) * w
        ax.bar(
            x + offset,
            aucs,
            width=w,
            color=colors[idx % len(colors)],
            alpha=0.88,
            label=f"{rep['judge']} (Overall AUC={rep['roc_auc']:.3f})",
        )
        for xi, val in enumerate(aucs):
            ax.text(xi + offset, val + 0.015, f"{val:.2f}", ha="center", fontsize=8.5)
    ax.axhline(0.80, color="#ef4444", linestyle="--", lw=1.2, label="Validation Threshold (0.80)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Perturbation Detection ROC-AUC")
    ax.set_title("Phase 7 Faithfulness Judge Validation Across 400 Perturbation Cases")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(JUDGE_DIR / "judge_validation.png")
    fig.savefig(FIGURES_DIR / "judge_validation.png")
    plt.close(fig)


def _plot_retrieval_vs_generation(df: pd.DataFrame) -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, ds, title in zip(
        axes,
        ["hotpotqa", "qasper"],
        ["HotpotQA (250 Multi-Hop Queries)", "Qasper (150 Scientific QA Queries)"],
        strict=True,
    ):
        sub = df[(df["dataset"] == ds) & (df["reader"] == "roberta_squad2")].sort_values("context_recall@5")
        ax.plot(sub["context_recall@5"], sub["token_f1"], marker="o", lw=2, color="#2563eb", label="Token-F1")
        ax.plot(sub["context_recall@5"], sub["faithfulness"], marker="s", lw=2, linestyle="--", color="#10b981", label="NLI Faithfulness")
        for _, r in sub.iterrows():
            ax.annotate(
                str(r["pipeline"]).replace("_", "\n"),
                (r["context_recall@5"], r["token_f1"]),
                textcoords="offset points",
                xytext=(4, 5),
                fontsize=7.5,
            )
        ax.set_xlabel("Context Recall@5")
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(GEN_DIR / "retrieval_vs_generation.png")
    fig.savefig(FIGURES_DIR / "retrieval_vs_generation.png")
    plt.close(fig)


def main() -> None:
    set_global_seed(42)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)

    hotpot = load_dataset("hotpotqa")
    qasper = load_dataset("qasper")

    # =========================================================================
    # 1. JUDGE VALIDATION ON 400-EXAMPLE PERTURBATION BENCHMARK
    # =========================================================================
    logger.info("=== Building 400-case real-data perturbation suite (HotpotQA corpus) ===")
    cases = build_perturbation_benchmark(hotpot, n_per_perturbation=50, seed=42)
    prems = [c.context for c in cases]
    hyps = [c.claim for c in cases]

    nli_judge = NLIFaithfulnessJudge(batch_size=64)
    nli_scores = nli_judge.score_claim_pairs(prems, hyps)
    nli_report = evaluate_judge_on_benchmark(nli_judge.name, nli_scores, cases, threshold=0.50)

    lex_judge = LexicalOverlapJudge()
    lex_scores = lex_judge.score_claim_pairs(prems, hyps)
    lex_report = evaluate_judge_on_benchmark(lex_judge.name, lex_scores, cases, threshold=0.50)

    judge_reports = [nli_report, lex_report]
    agreements: dict[str, Any] = {
        "nli_vs_lexical": inter_judge_agreement(nli_scores, lex_scores, threshold=0.50)
    }

    # Optional Gemini LLM Judge (only if GEMINI_API_KEY is explicitly set in env)
    gemini_client: CachedLLMClient | None = None
    if os.environ.get("GEMINI_API_KEY", "").strip():
        logger.info("GEMINI_API_KEY detected; validating Gemini judge on 100-case stratified subset...")
        gemini_client = CachedLLMClient(
            GeminiLLMProvider(model_name="gemini-2.5-flash-lite"),
            cache_dir=Path("llm_cache"),
            max_calls=1500,
            requests_per_minute=12,
        )
        gem_judge = GeminiFaithfulnessJudge(gemini_client)
        # Stratified 80-case subset (40 faithful + 10 per perturbation) to respect rate limits
        sub_cases = cases[:40] + cases[200:210] + cases[250:260] + cases[300:310] + cases[350:360]
        gem_scores = gem_judge.score_claim_pairs([c.context for c in sub_cases], [c.claim for c in sub_cases])
        gem_report = evaluate_judge_on_benchmark(gem_judge.name, gem_scores, sub_cases, threshold=0.50)
        judge_reports.append(gem_report)
    else:
        logger.info("GEMINI_API_KEY not set — running full offline study with validated local NLI judge & RoBERTa-SQuAD2 reader.")

    (JUDGE_DIR / "judge_validation.json").write_text(
        json.dumps(
            {
                "n_cases": len(cases),
                "judges": judge_reports,
                "inter_judge_agreement": agreements,
                "gemini_enabled": gemini_client is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _plot_judge_validation(judge_reports)

    logger.info(
        "Judge Validation | NLI AUC=%.4f (validated=%s) | Lexical Baseline AUC=%.4f (validated=%s)",
        nli_report["roc_auc"],
        nli_report["validated"],
        lex_report["roc_auc"],
        lex_report["validated"],
    )
    assert nli_report["validated"], f"NLI judge failed validation gate! AUC={nli_report['roc_auc']}"

    # =========================================================================
    # 2. END-TO-END RAG EVALUATION ON FIXED SAMPLES (HotpotQA 250 + Qasper 150)
    # =========================================================================
    rng = random.Random(42)
    hp_test_ids = sorted(hotpot.queries["test"].keys())
    rng.shuffle(hp_test_ids)
    hp_sample_ids = hp_test_ids[:250]

    # For Qasper, sample 150 answerable test queries with non-empty extractive/abstractive answers
    qa_candidates = sorted(
        qid
        for qid, q in qasper.queries["test"].items()
        if q.answers and q.answer_type in ("extractive", "abstractive", "yes_no")
    )
    rng.shuffle(qa_candidates)
    qa_sample_ids = qa_candidates[:150]

    reader = ExtractiveQAReader(model_name="deepset/roberta-base-squad2")

    eval_plan: list[tuple[str, Any, list[str], list[tuple[str, str]]]] = [
        (
            "hotpotqa",
            hotpot,
            hp_sample_ids,
            [
                ("bm25_default", "lexical"),
                ("dense_bge_small", "dense"),
                ("hybrid_zscore_bge", "hybrid"),
                ("hybrid_rrf_bge_rerank", "reranked"),
                ("finetuned_hybrid_ce", "finetuned"),
                ("oracle_gold_context", "oracle"),
            ],
        ),
        (
            "qasper",
            qasper,
            qa_sample_ids,
            [
                ("bm25_default", "lexical"),
                ("dense_bge_small", "dense"),
                ("hybrid_zscore_bge", "hybrid"),
                ("bm25_rerank", "reranked"),
                ("chunked_recursive_256_hybrid", "chunked"),
                ("oracle_gold_context", "oracle"),
            ],
        ),
    ]

    rows: list[dict[str, Any]] = []
    sample_answers_ui: list[dict[str, Any]] = []

    for ds_name, bundle, sample_qids, pipelines in eval_plan:
        logger.info("=== Phase 7 End-to-End RAG: %s (%d queries) ===", ds_name, len(sample_qids))
        questions = [bundle.queries["test"][qid].text for qid in sample_qids]

        for pipe_name, family in pipelines:
            run = None if pipe_name == "oracle_gold_context" else _load_run(ds_name, pipe_name)

            contexts_per_q: list[list[tuple[str, str]]] = []
            ctx_prec_list: list[float] = []
            ctx_rec_list: list[float] = []

            for qid in sample_qids:
                qrel = bundle.qrels["test"][qid]
                if pipe_name == "oracle_gold_context":
                    top5 = list(qrel.keys())[:5]
                else:
                    assert run is not None
                    top5 = sort_run_scores(run.get(qid, {}))[:5]

                ctx_prec_list.append(context_precision_at_k(top5, qrel, k=5))
                ctx_rec_list.append(context_recall_at_k(top5, qrel, k=5))

                # For Qasper full-text papers, focus each passage on the best query-matching window (2200 chars)
                # or gold evidence window for oracle so RoBERTa-SQuAD2 reads relevant text
                passages: list[tuple[str, str]] = []
                q_terms = set(bundle.queries["test"][qid].text.lower().split())
                for did in top5:
                    doc_txt = bundle.corpus[did].full_text
                    if ds_name == "qasper" and len(doc_txt) > 2200:
                        if pipe_name == "oracle_gold_context" and bundle.queries["test"][qid].evidence_spans:
                            sp0 = bundle.queries["test"][qid].evidence_spans[0]
                            st = max(0, int(sp0["start_char"]) - 200)
                            snippet = doc_txt[st : st + 2200]
                        else:
                            # Best 1500-char window by lexical query overlap
                            best_win = doc_txt[:2200]
                            best_ov = -1
                            for pos in range(0, min(len(doc_txt), 18000), 1000):
                                win = doc_txt[pos : pos + 2000]
                                ov = sum(1 for w in q_terms if len(w) > 3 and w in win.lower())
                                if ov > best_ov:
                                    best_ov = ov
                                    best_win = win
                            snippet = best_win
                    else:
                        snippet = doc_txt[:2200]
                    passages.append((did, snippet))
                contexts_per_q.append(passages)

            reader_outs = reader.answer_batch(questions, contexts_per_q, batch_size=64)

            # Evaluate EM, Token-F1, Citation F1
            em_list: list[float] = []
            f1_list: list[float] = []
            cit_f1_list: list[float] = []
            statements: list[str] = []
            ctx_texts_only: list[list[str]] = []

            for qid, rout, ctxs in zip(sample_qids, reader_outs, contexts_per_q, strict=True):
                gold_ans = bundle.queries["test"][qid].answers
                gold_docs = list(bundle.qrels["test"][qid].keys())
                em_list.append(exact_match(rout.answer, gold_ans))
                f1_list.append(token_f1(rout.answer, gold_ans))
                cit_f1_list.append(citation_metrics(rout.cited_doc_ids, gold_docs)["citation_f1"])
                # Statement checked for faithfulness against retrieved passages
                statements.append(rout.supporting_statement or rout.answer)
                ctx_texts_only.append([txt for _, txt in ctxs])

            # Score faithfulness with validated NLI judge
            faith_results = nli_judge.evaluate_answers(statements, ctx_texts_only)
            faith_scores = [fr.faithfulness_score for fr in faith_results]
            sup_fracs = [fr.supported_fraction for fr in faith_results]

            f1_ci = bootstrap_ci(f1_list, seed=42)
            faith_ci = bootstrap_ci(faith_scores, seed=42)

            mean_f1 = float(np.mean(f1_list))
            mean_faith = float(np.mean(faith_scores))
            rag_composite = (
                (2.0 * mean_f1 * mean_faith) / (mean_f1 + mean_faith)
                if (mean_f1 + mean_faith) > 0
                else 0.0
            )

            row = {
                "dataset": ds_name,
                "pipeline": pipe_name,
                "family": family,
                "reader": "roberta_squad2",
                "n_queries": len(sample_qids),
                "context_precision@5": round(float(np.mean(ctx_prec_list)), 5),
                "context_recall@5": round(float(np.mean(ctx_rec_list)), 5),
                "exact_match": round(float(np.mean(em_list)), 5),
                "token_f1": round(mean_f1, 5),
                "token_f1_ci_low": round(f1_ci.ci_low, 5),
                "token_f1_ci_high": round(f1_ci.ci_high, 5),
                "citation_f1": round(float(np.mean(cit_f1_list)), 5),
                "faithfulness": round(mean_faith, 5),
                "faithfulness_ci_low": round(faith_ci.ci_low, 5),
                "faithfulness_ci_high": round(faith_ci.ci_high, 5),
                "supported_claim_rate": round(float(np.mean(sup_fracs)), 5),
                "rag_composite_hm": round(rag_composite, 5),
                "reader_latency_ms": round(float(np.mean([r.latency_ms for r in reader_outs])), 2),
                "llm_cost_usd": 0.0,
            }
            rows.append(row)
            logger.info(
                "  %-28s | CtxR@5=%.3f | EM=%.3f | F1=%.3f | Faith=%.3f | CitF1=%.3f",
                pipe_name,
                row["context_recall@5"],
                row["exact_match"],
                row["token_f1"],
                row["faithfulness"],
                row["citation_f1"],
            )

            # Export 12 representative licence-safe examples per dataset (for Faithfulness Lab UI)
            if pipe_name in ("bm25_default", "hybrid_zscore_bge", "finetuned_hybrid_ce", "chunked_recursive_256_hybrid"):
                for idx in range(min(8, len(sample_qids))):
                    qid = sample_qids[idx]
                    rout = reader_outs[idx]
                    fr = faith_results[idx]
                    sample_answers_ui.append(
                        {
                            "dataset": ds_name,
                            "licence": bundle.licence_info["licence"],
                            "query_id": qid,
                            "question": bundle.queries["test"][qid].text,
                            "gold_answers": bundle.queries["test"][qid].answers[:2],
                            "pipeline": pipe_name,
                            "family": family,
                            "answer": rout.answer,
                            "supporting_statement": rout.supporting_statement[:400],
                            "cited_doc_ids": rout.cited_doc_ids,
                            "token_f1": round(f1_list[idx], 4),
                            "exact_match": round(em_list[idx], 4),
                            "context_recall@5": round(ctx_rec_list[idx], 4),
                            "faithfulness": fr.faithfulness_score,
                            "claims": [
                                {
                                    "claim": c.claim[:300],
                                    "entailment_score": c.entailment_score,
                                    "contradiction_score": c.contradiction_score,
                                    "supported": c.supported,
                                }
                                for c in fr.claims
                            ],
                        }
                    )

            # Optional Gemini generative reader on 60 HotpotQA queries if GEMINI_API_KEY is set
            if gemini_client is not None and ds_name == "hotpotqa" and pipe_name in ("bm25_default", "hybrid_zscore_bge"):
                gem_reader = GeminiGenerativeReader(gemini_client)
                sub_n = 60
                g_outs = [gem_reader.answer_one(questions[i], contexts_per_q[i]) for i in range(sub_n)]
                g_em = [exact_match(g_outs[i].answer, bundle.queries["test"][sample_qids[i]].answers) for i in range(sub_n)]
                g_f1 = [token_f1(g_outs[i].answer, bundle.queries["test"][sample_qids[i]].answers) for i in range(sub_n)]
                g_faith = nli_judge.evaluate_answers(
                    [g.answer for g in g_outs], [[t for _, t in contexts_per_q[i]] for i in range(sub_n)]
                )
                gf1 = float(np.mean(g_f1))
                gfa = float(np.mean([f.faithfulness_score for f in g_faith]))
                rows.append(
                    {
                        "dataset": ds_name,
                        "pipeline": pipe_name,
                        "family": family,
                        "reader": gemini_client.provider.model_name,
                        "n_queries": sub_n,
                        "context_precision@5": round(float(np.mean(ctx_prec_list[:sub_n])), 5),
                        "context_recall@5": round(float(np.mean(ctx_rec_list[:sub_n])), 5),
                        "exact_match": round(float(np.mean(g_em)), 5),
                        "token_f1": round(gf1, 5),
                        "token_f1_ci_low": round(bootstrap_ci(g_f1, seed=42).ci_low, 5),
                        "token_f1_ci_high": round(bootstrap_ci(g_f1, seed=42).ci_high, 5),
                        "citation_f1": round(
                            float(
                                np.mean(
                                    [
                                        citation_metrics(
                                            g_outs[i].cited_doc_ids,
                                            list(bundle.qrels["test"][sample_qids[i]].keys()),
                                        )["citation_f1"]
                                        for i in range(sub_n)
                                    ]
                                )
                            ),
                            5,
                        ),
                        "faithfulness": round(gfa, 5),
                        "faithfulness_ci_low": round(bootstrap_ci([f.faithfulness_score for f in g_faith], seed=42).ci_low, 5),
                        "faithfulness_ci_high": round(bootstrap_ci([f.faithfulness_score for f in g_faith], seed=42).ci_high, 5),
                        "supported_claim_rate": round(float(np.mean([f.supported_fraction for f in g_faith])), 5),
                        "rag_composite_hm": round((2 * gf1 * gfa) / max(1e-9, gf1 + gfa), 5),
                        "reader_latency_ms": round(float(np.mean([g.latency_ms for g in g_outs])), 2),
                        "llm_cost_usd": round(sum(g.cost_usd for g in g_outs), 6),
                    }
                )

    reader.release_gpu()
    nli_judge.release_gpu()

    df = pd.DataFrame(rows)
    df.to_csv(GEN_DIR / "rag_eval.csv", index=False)
    (GEN_DIR / "rag_eval_detailed.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "llm_usage": gemini_client.usage_summary() if gemini_client else {"mode": "offline_local"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (GEN_DIR / "sample_answers.json").write_text(
        json.dumps(sample_answers_ui, indent=2), encoding="utf-8"
    )
    _plot_retrieval_vs_generation(df)

    with mlflow_run("ragarena", "phase7_generation_judges", params={"n_perturbation_cases": len(cases)}) as mlf:
        if mlf is not None:
            mlf.log_metric("nli_judge_perturbation_auc", float(nli_report["roc_auc"]))
            mlf.log_metric("lexical_judge_perturbation_auc", float(lex_report["roc_auc"]))

    print("\n=== PHASE 7 END-TO-END RAG SUMMARY ===")
    print(
        df[["dataset", "pipeline", "reader", "context_recall@5", "exact_match", "token_f1", "faithfulness", "rag_composite_hm"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
