# RAG Arena — Session Progress

> Read this file and [decisions.md](decisions.md) at the start of any new session.

## Phase Checklist

| Phase | Title | Status | Commit | Key Output / Notes |
|---|---|---|---|---|
| 0 | Scaffold, tooling & Git | Done | `9a9c26f` | Repo tree, `.venv` (Py 3.12.10, PyTorch 2.14.1+cu126 on RTX 4050 6 GB), utils, LLM cache, `decisions.md`, `ruff` + 4 tests passing |
| 1 | Data acquisition & corpus audit | Done | *(this commit)* | All 5 real datasets acquired & audited: SciFact (5,183 docs / 300 test), FiQA (57,638 / 648), NFCorpus (3,633 / 323), HotpotQA (37,426 / 1,000), Qasper (1,585 papers / 1,372 test, 15,353 evidence spans) |
| 2 | Evaluation library & `ranx` parity | In Progress | — | Retrieval + RAG metrics + bootstrap CIs + Holm tests |
| 3 | Retrieval baselines | Pending | — | Own BM25 (with parity), TF-IDF, 4 dense bi-encoders |
| 4 | Fusion, reranking & query transform | Pending | — | RRF, weighted fusion, cross-encoder reranking |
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
- **Phase 1 Corpus Audit (`results/audit/audit_summary.json`)**:
  - **BEIR SciFact**: 5,183 docs (mean 214.6 tok), 688 train / 121 dev (15% carved) / 300 test queries, 339 test qrels (7.67% multi-rel). Licence: CC BY-NC 2.0 (IDs/scores only in demo pack).
  - **BEIR FiQA-2018**: 57,638 docs (mean 132.9 tok), 5,500 train / 500 dev / 648 test queries, 1,706 test qrels (66.05% multi-rel). Licence: mixed/challenge terms (IDs/scores only).
  - **BEIR NFCorpus**: 3,633 docs (mean 233.8 tok), 2,590 train / 324 dev / 323 test queries, 12,334 test qrels (92.88% multi-rel, 38.2 rel/q). Licence: academic only (IDs/scores only).
  - **HotpotQA (Distractor)**: 37,426 paragraphs (mean 89.6 tok), 2,000 train / 1,000 dev / 1,000 test queries, 2,000 test qrels (100% 2-hop). Licence: CC BY-SA 4.0 (text snippets permitted).
  - **Qasper v0.3**: 1,585 full-text papers (mean 3,722.8 tok, p95 6,878.4 tok), 2,322 train / 945 dev / 1,372 test queries, 15,353 matched evidence spans (median rel position 0.535). Licence: CC BY 4.0 (text snippets permitted).

## Open Issues / Blockers
- None.

## Next Step
- Phase 2: Build the from-scratch evaluation library (`src/ragarena/evaluation/`) with retrieval metrics, RAG metrics, bootstrap 95% CIs, paired tests with Holm correction, `ranx` parity tests (≤ 1e-6), and `docs/metrics_explained.md`.
