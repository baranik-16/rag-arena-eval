# RAG Arena — Session Progress

> Read this file and [decisions.md](decisions.md) at the start of any new session.

## Phase Checklist

| Phase | Title | Status | Commit | Key Output / Notes |
|---|---|---|---|---|
| 0 | Scaffold, tooling & Git | Done | `9a9c26f` | Repo tree, `.venv` (Py 3.12.10, PyTorch 2.14.1+cu126 on RTX 4050 6 GB), utils, LLM cache, `decisions.md`, `ruff` + 4 tests passing |
| 1 | Data acquisition & corpus audit | Done | `4264226` | All 5 real datasets acquired & audited: SciFact (5,183 docs / 300 test), FiQA (57,638 / 648), NFCorpus (3,633 / 323), HotpotQA (37,426 / 1,000), Qasper (1,585 papers / 1,372 test, 15,353 evidence spans) |
| 2 | Evaluation library & `ranx` parity | Done | `eb3a773` | From-scratch retrieval/RAG/stats library, `docs/metrics_explained.md`, exact `ranx` parity (`<= 1e-6`) on synthetic & real runs |
| 3 | Retrieval baselines | Done | `71bfcc8` | Own BM25 (exact `rank-bm25` parity), TF-IDF, 4 dense bi-encoders on all 5 datasets + FiQA FAISS HNSW ablation |
| 4 | Fusion, reranking & query transform | Done | `dc7fc8b` | RRF, min-max/z-score fusion, RM3 expansion, cross-encoder reranking & depth ablation (`M=20,50,100`) across all 5 datasets |
| 5 | Chunking study | Done | `146e783` | 10 chunking strategies × 3 retrievers on Qasper + FiQA long-doc slice; evidence-split rate (`39.2%` -> `0.02%`), 12 Qasper UI previews exported |
| 6 | Fine-tuning bi- & cross-encoder | Done | `1130050` | 3-seed fine-tuned MiniLM-L6 (`+0.0211` in-domain FiQA) & listwise CE (`+0.0101` FiQA, `0.8534` HotpotQA) + BM25-neg collapse ablation + 3 zero-leakage tests |
| 7 | Generation, faithfulness & judge validation | Done | `0b68e6a` | SummaC-ZS NLI judge validated (`AUC=1.000, F1=0.995, FPR=1%`, lexical rejected at `71.5% FPR`); end-to-end RAG eval on 250 HotpotQA + 150 Qasper queries |
| 8 | Optuna tuning, grid, trade-offs & selection | Done | `3540a2c` | 40-trial Optuna dev studies, master leaderboard (`20` pipelines), Pareto frontier, Type-II ANOVA importance (`retriever 15.9% > fusion 9.3% > reranker 6.1%`), `reports/model_selection.md` |
| 9 | Learned query router | Done | `4843d0a` | Ridge / LightGBM / PyTorch MLP utility routers on 3,643 pooled test queries: Ridge beats best single (`0.5282` vs `0.5179`, `p=0.001`) at `-37.7%` latency; LODO cross-dataset eval + 2D UMAP + `248 KB` router artifact |
| 10 | Failure analysis | Done | `9f8e15a` | 6-category failure atlas on 3,643 test queries + 400-query QA/NLI subset; `0.8387` CV ROC-AUC failure predictor; `reports/error_analysis.md` |
| 11 | Demo pack & FastAPI | Done | `b44959e` | `4.18 MB` licence-compliant gzipped demo pack in `artifacts/` + 17 typed FastAPI endpoints + live router/retrieve + 6 API tests + `scripts/dev.ps1` |
| 12 | Frontend design system & Dark Mode Wipe | Done | `e5a39ab` | Vite + React + TS + Tailwind v4 OKLCH tokens, alpha borders, `<Icon />` (1.75), `<SwapIcon />`, all motion primitives, View Transitions circular Dark Mode Wipe (zero FOUC), `/design` route |
| 13 | All 10 Frontend screens | Done | `563a450` | Overview, Arena (hero), Query Inspector (virtualized + swipe + D3 flow + Stage-the-Focus), Chunking Lab (rubber slider + Qasper spans), Trade-offs, Router Lab (live predict + UMAP), Failure Atlas, Faithfulness Lab, Notebook (hold-to-clear), About |
| 14 | Motion polish, UX laws audit, a11y & QA | Done | `cb807b6` | Code-split Vite bundle, skip-link & ARIA fixes, Add-note swipe action, `docs/ux_decisions.md`, automated Playwright QA (`scripts/qa_verify.mjs`): 0 console errors across all 11 screens & 360/768/1440px |
| 15 | Screenshots, README, Report & v1.0.0 | Done | `94c5505` | 25 light/dark/mobile PNGs + 2 animated GIFs (`dark-mode-wipe.gif`, `arena-resort.gif`), `README.md`, `reports/REPORT.md`, `reports/MODEL_CARD.md`, `scripts/reproduce_all.ps1`, tagged `v1.0.0` |

## UI v2 Redesign Checklist (Branch `ui-v2` -> `v1.1.0`)

| Phase | Title | Status | Commit | Key Output / Notes |
|---|---|---|---|---|
| R0 | Audit, research & direction | Done | `be60bf5` | Baseline checks green (44/44 pytest, ruff, eslint, vite build); browser research of 5 references; `docs/design_direction.md`, `docs/decisions.md` §7, `ui-v2` branch |
| R1 | Design system overhaul & dimmer | Done | `085d141` | Paper/slate tokens, OFL fonts + variable `Roboto Flex`, Phosphor icons (`framer-motion` & `lucide-react` removed), hairline primitives, AA-verified Theme Dimmer (F5), Stop-Motion toggle, UndoToast, `/design` route |
| R2 | Interaction infrastructure | Done | `0d72348` | `<Scrub />` (F1), Command Palette & keyboard nav (`Ctrl+K`, `/`, `?`, structured parser) (F2), Crossfilter store & Scope Strip (F13), schematic `ChartKit`, 7 Vitest unit tests |
| R3 | Data artefacts & FastAPI endpoints | Done | `9593718` | `scripts/export_ui_v2_artifacts.py` (`story`, `landscape`, `constellation` MDS on 3,643q, `latency_breakdown`, `rail_grid`; `4.29 MB` total), 6 additive FastAPI endpoints, results-parity tests (`46/46` pytest) |
| R4 | Screens, Part 1 | Done | `a191373` | Scrollytelling Overview (F6 + inline `<Scrub />` F1 + F7), Arena (`j/k` + `Space` peek + `1-9` + Crossfilter + Constellation MDS F9 + Rail Builder F10), Chunking Lab (`<Scrub />` ghost trail + `d3-contour` Quality Landscape F4) |
| R5 | Screens, Part 2 | Done | `8451561` | Query Inspector (Canvas Rank River F3 + static table, Loupe Compare F11, Latency Flame F12, `j/k` + `Space`), Trade-offs (`d3-contour` F4 + Crossfilter F13), rebuilt Router / Failure / Faithfulness / About, infinite pan/zoom Investigation Board (F8) with minimap, connectors, List View & Undo-toast clear |
| R6 | QA, accessibility & performance | Done | *(this commit)* | Fixed `RankRiverCanvas` `useEffect` deps (0 ESLint warnings); `scripts/qa_verify.mjs` passed across all 11 routes at 360/768/1440px, Paper/Mid/Slate dimmer, Stop-Motion + `prefers-reduced-motion`, keyboard-only palette/scrub/peek/board/river flows, 0 console/page errors; rewrote `docs/ux_decisions.md` as factual table |
| R7 | Screenshots, README & `v1.1.0` | In Progress | — | Remove stale v1 images, capture new PNGs/GIFs, factual README rewrite, merge to `main`, tag `v1.1.0` |

## Latest Key Results
- **Phase 11 Demo Pack & FastAPI (`artifacts/`, `api/`, `tests/test_api.py`)**:
  - **Self-contained demo pack**: **4.18 MB** total (12× under the 50 MB limit), with gzipped stratified query packs (200 queries × 5 datasets) and automated test enforcement verifying zero raw text for non-redistributable datasets (SciFact, FiQA, NFCorpus).
  - **Typed FastAPI backend**: 17 endpoints (`/health`, `/overview`, `/datasets`, `/pipelines`, `/leaderboard`, `/queries/{dataset}`, `/queries/{dataset}/{query_id}`, `/chunking`, `/chunking/{dataset}/{doc_id}`, `/tradeoffs`, `/importance`, `/router`, `/router/predict`, `/failures`, `/judges`, `/generation`, `/metrics-info`, `/live/retrieve`) with full demo-pack fallback and live LightGBM router inference.
- **Phase 10 Failure Analysis & Error Atlas (`results/failures/`, `reports/error_analysis.md`)**:
  - **Pooled 3,643 test queries**: `hybrid_rrf_bge_rerank` achieves **56.1%** success (`hybrid_zscore_bge` **55.6%**, `dense_bge_small` **49.8%**, `bm25_default` **46.3%**).
  - **Signature failure modes by dataset (`hybrid_zscore_bge`)**: SciFact 87.7% success (9.0% ranking miss); FiQA 68.2% success (14.0% retrieval + 17.7% ranking miss); NFCorpus 72.8% success; HotpotQA 74.2% success (**22.3% multi-hop partial support**); Qasper 25.1% success (**41.8% retrieval miss**, 18.4% ranking miss, **12.4% chunk-boundary split** — 28.8% of all Qasper test queries have ≥1 gold evidence span split under `fixed_256_o20`).
  - **QA sample (250 HotpotQA + 150 Qasper)**: Distractor-induced reader errors (`10.0%` HotpotQA / `20.7%` Qasper on `hybrid_zscore_bge`) dominate unfaithful generation (`2.8%` / `0.0%`).
  - **Failure predictor (5-fold CV L2 Logistic Regression on `hybrid_zscore_bge`)**: **ROC-AUC = `0.8387 ± 0.0113`**, led by `bm25_top1` (`r=-0.413`), `dense_std` (`r=-0.388`), and `bm25_dense_jaccard_10` (`r=-0.380`).
- **Phase 9 Learned Query Router (`results/router/router_results.json`, `artifacts/router_model.joblib`)**:
  - **Pooled test evaluation (3,643 queries across 5 datasets; Best Single = `hybrid_rrf_bge_rerank` `0.5179` @ `119.0 ms`; Per-Query Oracle = `0.5850`)**:
    - **`ridge (λ=0.015)`**: **`0.5282`** (`95% CI [0.5150, 0.5421]`, **Δ = +0.0103**, paired bootstrap **`p = 0.0010`**), closing **15.4%** of the Oracle gap at **`74.1 ms`** mean latency (**37.7% latency savings** vs always reranking).
    - **`ridge (λ=0.0)`**: **`0.5280`** (**Δ = +0.0101**, **`p = 0.0005`**), `81.1 ms` (**31.9% faster**).
    - **`lightgbm (λ=0.0 / 0.015)`**: `0.5170` (`72.6 ms`, `-39.0%` lat) / `0.5162` (`66.9 ms`, `-43.8%` lat); **`mlp (λ=0.0)`**: `0.5169` (`73.7 ms`); **`lightgbm_text_only`**: `0.5142` (`81.8 ms`). Strong L2 regularization (Ridge) beats tree/MLP models on noisy per-query nDCG targets.
  - **Top features**: Stage-1 score geometry (`dense_std`, `bm25_ratio_1_5`, `dense_gap_1_10`, `bm25_dense_jaccard_10`) + query PCA coordinates (`emb_pca_1/2`) + `n_chars`.
  - **Leave-One-Dataset-Out (LODO) cross-dataset generalization**: Near parity with best single on SciFact (`-0.0021`), HotpotQA (`-0.0081`), FiQA (`-0.0146`), NFCorpus (`-0.0191`) at 35–50% lower latency, but drops `-0.0477` on held-out Qasper because short-passage training sets cannot teach long-document dense truncation.
- **Phase 8 Optuna Tuning, Trade-Offs & Model Selection (`results/leaderboard.csv`, `reports/model_selection.md`)**:
  - **Pre-registered winners**: Best Overall (≤150 ms) & Best Quality = **`hybrid_zscore_bge`** (`0.5293` macro nDCG@10, `57.9 ms` p95, `$0.080/10k q`, Pareto-optimal); Best Cheap (≤20 ms) = **`bm25_rm3`** (`0.4431`, `10.5 ms` p95, `$0.0023/10k q`, 35× cheaper).
  - **Optuna dev study (40 trials, TPE)**: Selected `dense_bge_small + zscore (alpha=0.385)` (`0.5255` dev → `0.5201` test, Pareto-optimal).
  - **Type-II ANOVA within-dataset importance**: `retriever` (**15.9%**, `p=0.010`) > `fusion` (**9.3%**, `p=0.029`) > `reranker` (**6.1%**, `p=0.014`); remaining ~68% is dataset × retriever interaction, motivating Phase 9 routing.
- **Phase 7 Generation, Faithfulness & Judge Validation (`results/judges/judge_validation.json`, `results/generation/rag_eval.csv`)**:
  - **Judge validation (400 real perturbation cases)**: SummaC-ZS `nli_deberta_v3_small` passed all gates (**AUC = `1.000`, F1 = `0.995`, FPR = `1.0%`**; paragraph-level NLI previously failed at `20.5% TPR`, confirming Laban et al. 2022). Lexical overlap baseline was **rejected** (`FPR = 71.5%`, 100% false-accept on contradictions/entity swaps).
  - **End-to-end RAG (`deepset/roberta-base-squad2`, offline local)**:
    - HotpotQA (250q): `hybrid_rrf_bge_rerank` leads non-oracle (`EM=0.212`, `F1=0.3230`, `Faith=0.9633`, `HM=0.4838`), vs `oracle_gold_context` (`EM=0.328`, `F1=0.4470`) — exposing a **+38% distractor-error gap** even at `83%` top-5 context recall.
    - Qasper (150q): `chunked_recursive_256_hybrid` leads non-oracle (`F1=0.0669`, `HM=0.1252`), vs `oracle_gold_context` (`F1=0.2873`) — exposing full-paper evidence localization as the dominant bottleneck.
- **Phase 6 Fine-Tuning (`results/finetune.csv`, `finetune_bm25_neg_ablation.csv`)**:
  - **Bi-Encoder (`all-MiniLM-L6-v2`, 3 seeds, dense-mined hard negs + InfoNCE)**: In-domain FiQA `0.3686` → **`0.3897 ± 0.0028`** (`+0.0211`, R@10 `0.4413 → 0.4660`); cross-domain forgetting: SciFact `-0.0037`, NFCorpus `-0.0082`, HotpotQA `-0.0113`.
  - **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`, 3 seeds, listwise InfoNCE)**: In-domain FiQA `0.3901` → **`0.4002 ± 0.0035`** (`+0.0101`, R@10 `0.4677 → 0.4796`); cross-domain positive transfer on HotpotQA `0.8492` → **`0.8534`** (new best!), mild drift on SciFact (`-0.0150`) and NFCorpus (`-0.0067`).
  - **Negative-mining ablation**: BM25-only hard negatives + BCE collapsed CE on FiQA (`0.3901 → 0.2016`) due to lexical-overlap shortcut bias; dense-mined hard negatives (top-5 skipped) + listwise loss recovered `+0.1986` nDCG@10.
- **Phase 5 Chunking Study (`results/chunking/chunking_results.csv`, `chunk_previews.json`)**:
  - Chunking rescues Qasper `dense_bge_small` from unchunked `0.1751` → **`0.2221`** (`semantic_bge`, +26.8% relative) and `0.2197` (`fixed_128_o20`); `recursive_256` achieves top BM25 (`0.3002`, only 2.1% split rate).
  - Evidence-split rate drops from **39.24%** (`fixed_128_o0`) → **26.41%** (`fixed_128_o20`) → **8.08%** (`fixed_256_o20`) → **2.10%** (`recursive_256`) → **1.41%** (`fixed_512_o20`) → **0.02%** (`parent_child_128_512`, Hybrid SpanR@10 = `0.2687`).
  - On FiQA long-doc slice (>=300 tok), `fixed_512_o20` strongly beats `fixed_128_o20` for both BM25 (`0.4035` vs `0.3314`) and BGE (`0.5811` vs `0.5198`).
- **Phase 4 Fusion, Reranking & Query Transformation (`results/fusion_rerank.csv`, `results/rerank_depth_ablation.json`)**:
  - Top macro-avg Test nDCG@10 (5 datasets): `hybrid_zscore_bge` **0.5293** (57.9 ms p95), `hybrid_minmax_bge` **0.5270** (57.8 ms), `hybrid_rrf_gte_rerank` **0.5265** (115.2 ms), `hybrid_rrf_bge_rerank` **0.5260** (119.0 ms), `hybrid_rrf_bge` **0.5072** (57.7 ms), `bm25_rm3` **0.4431** (10.5 ms).
  - Key finding: Dev-tuned weighted score fusion (`hybrid_zscore_bge`) beats unweighted RRF by +0.0221 macro nDCG@10 AND matches/edges out off-the-shelf MS-MARCO cross-encoder reranking at half the latency (58 ms vs 119 ms). Reranking delivers huge lifts on BM25 (+0.1165 on HotpotQA, +0.0556 on Qasper, +0.0653 on FiQA) but slightly hurts strong BGE rankings on specialized SciFact/FiQA domains.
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
- Phase R6 (QA, Accessibility & Performance): Run Playwright end-to-end smoke tests (`scripts/qa_v2.mjs`) across 360px/768px/1280px+, Paper/Mid/Slate dimmer, Stop-Motion and `prefers-reduced-motion`, keyboard-only operation of palette/scrub/board list/rank river table/loupe, 0 console errors; rewrite `docs/ux_decisions.md` as a factual table (`Feature | Where Used | Purpose | Fallback`).
