# RAG Arena — Session Progress

> Read this file and [decisions.md](decisions.md) at the start of any new session.

## Phase Checklist

| Phase | Title | Status | Commit | Key Output / Notes |
|---|---|---|---|---|
| 0 | Scaffold, tooling & Git | Done | `9a9c26f` | Repo tree, `.venv` (Py 3.12.10, PyTorch 2.14.1+cu126 on RTX 4050 6 GB), utils, LLM cache, `decisions.md`, `ruff` + 4 tests passing |
| 1 | Data acquisition & corpus audit | Done | `4264226` | All 5 real datasets acquired & audited: SciFact (5,183 docs / 300 test), FiQA (57,638 / 648), NFCorpus (3,633 / 323), HotpotQA (37,426 / 1,000), Qasper (1,585 papers / 1,372 test, 15,353 evidence spans) |
| 2 | Evaluation library & `ranx` parity | Done | `eb3a773` | From-scratch retrieval/RAG/stats library, `docs/metrics_explained.md`, exact `ranx` parity (`<= 1e-6`) on synthetic & real runs |
| 3 | Retrieval baselines | Done | *(this commit)* | Own BM25 (exact `rank-bm25` parity), TF-IDF, 4 dense bi-encoders on all 5 datasets + FiQA FAISS HNSW ablation |
| 4 | Fusion, reranking & query transform | In Progress | — | RRF, weighted fusion, cross-encoder reranking |
| 5 | Chunking study | Pending | — | Fixed, sentence, recursive, semantic, parent-doc on Qasper |
| 6 | Fine-tuning bi- & cross-encoder | Pending | — | Contrastive + hard negatives, 3 seeds, in/cross-domain |
| 7 | Generation, faithfulness & judge validation | Pending | — | Extractive + optional Gemini, NLI judge perturbation AUC |
| 8 | Optuna tuning, grid, trade-offs & selection | Pending | — | Pareto frontier, ANOVA config importance, selection report |
| 9 | Learned query router | Pending | — | LR / LightGBM / MLP vs best single vs oracle + UMAP |
| 10 | Failure analysis | Pending | — | 6-category failure atlas & error analysis report |
| 11 | Demo pack & FastAPI | Pending | — | `<50 MB` artifacts + full typed REST API + live endpoint |
| 12 | Frontend design system & Dark Mode Wipe | Pending | — | OKLCH tokens, primitives, View Transitions circular wipe |
| 13 | All 10 Frontend screens | Pending | — | Arena, Query Inspector, Chunking, Trade-offs, Router, etc. |
| 14 | Motion polish, UX laws audit, a11y & QA | Pending | — | Fitts/Hick/Doherty, keyboard, AA contrast, Playwright QA |
| 15 | Screenshots, README, Report & v1.0.0 | Pending | — | Playwright captures + GIFs, README, REPORT, MODEL_CARD, tag |

## Latest Key Results
- **Phase 3 Retrieval Baselines (`results/baselines.csv`, `results/faiss_ablation.json`)**:
  - Macro-avg Test nDCG@10 across 5 datasets: `dense_bge_small` **0.4917**, `dense_gte_small` **0.4855**, `dense_e5_small` **0.4807**, `bm25_tuned` **0.4423**, `bm25_default` **0.4399**, `dense_minilm` **0.4374**, `tfidf` **0.4155**.
  - Key finding: On long-doc **Qasper** (3,723 tok avg), `bm25_tuned` (**0.2953**) crushes all dense models (`0.173–0.197`) due to 512-token truncation; on **FiQA** (57.6k docs), `dense_bge_small` (**0.4030**) beats BM25 (**0.2337**) by +72% relative.
  - FAISS HNSW ablation (FiQA, `bge-small`): Exact search `0.4030` (4.28 ms) vs HNSW `efSearch=32` `0.3878` (0.22 ms) vs `efSearch=128` `0.3999` (0.70 ms).
- **Phase 2 Evaluation Library (`results/eval_parity_report.json`)**:
  - Verified exact parity against `ranx==0.3.21` across 11 metrics (`ndcg_burges@10`, `ndcg@10`, `mrr@10`, `map@10`, `map@100`, `recall@1/5/10/20`, `hit_rate@5/10`):
    - `synthetic_graded_100q`: max abs diff `2.78e-17`
    - `synthetic_binary_100q`: max abs diff `5.55e-17`
    - `real_scifact_test_300q`: max abs diff `1.39e-17`
    - `real_nfcorpus_test_323q_graded`: max abs diff `0.00e+00`
- **Phase 1 Corpus Audit (`results/audit/audit_summary.json`)**:
  - **BEIR SciFact**: 5,183 docs (mean 214.6 tok), 688 train / 121 dev (15% carved) / 300 test queries, 339 test qrels (7.67% multi-rel). Licence: CC BY-NC 2.0 (IDs/scores only in demo pack).
  - **BEIR FiQA-2018**: 57,638 docs (mean 132.9 tok), 5,500 train / 500 dev / 648 test queries, 1,706 test qrels (66.05% multi-rel). Licence: mixed/challenge terms (IDs/scores only).
  - **BEIR NFCorpus**: 3,633 docs (mean 233.8 tok), 2,590 train / 324 dev / 323 test queries, 12,334 test qrels (92.88% multi-rel, 38.2 rel/q). Licence: academic only (IDs/scores only).
  - **HotpotQA (Distractor)**: 37,426 paragraphs (mean 89.6 tok), 2,000 train / 1,000 dev / 1,000 test queries, 2,000 test qrels (100% 2-hop). Licence: CC BY-SA 4.0 (text snippets permitted).
  - **Qasper v0.3**: 1,585 full-text papers (mean 3,722.8 tok, p95 6,878.4 tok), 2,322 train / 945 dev / 1,372 test queries, 15,353 matched evidence spans (median rel position 0.535). Licence: CC BY 4.0 (text snippets permitted).

## Open Issues / Blockers
- None.

## Next Step
- Phase 4: Implement Reciprocal Rank Fusion (RRF), min-max and z-score weighted score fusion (weights tuned on `dev`), cross-encoder reranking (`ms-marco-MiniLM-L-6-v2` with dev-tuned rerank depth $M$), and offline RM3 lexical query expansion (+ optional cached Gemini HyDE/multi-query if key set). Evaluate across all 5 datasets.
