# RAG Arena — Session Progress

> Read this file and [decisions.md](decisions.md) at the start of any new session.

## Phase Checklist

| Phase | Title | Status | Commit | Key Output / Notes |
|---|---|---|---|---|
| 0 | Scaffold, tooling & Git | Done | *(this commit)* | Repo tree, `.venv` (Py 3.12.10, PyTorch 2.14.1+cu126 on RTX 4050 6 GB), utils, LLM cache, `decisions.md`, `ruff` + 4 tests passing |
| 1 | Data acquisition & corpus audit | In Progress | — | BEIR (SciFact, FiQA, NFCorpus), HotpotQA, Qasper |
| 2 | Evaluation library & `ranx` parity | Pending | — | Retrieval + RAG metrics + bootstrap CIs + Holm tests |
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
- *(Populated starting Phase 1)*

## Open Issues / Blockers
- None.

## Next Step
- Phase 1: Acquire real BEIR (SciFact, FiQA, NFCorpus), HotpotQA, and Qasper datasets from official sources, build unified loaders, run corpus audit, and record verified licences in `data/README.md`.
