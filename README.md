# RAG Arena — Evaluation-First Study & Explorer for Retrieval-Augmented Generation

**Most RAG pipelines are chosen by habit. RAG Arena measures each stage on real benchmarks.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-23_Endpoints-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tests](https://img.shields.io/badge/tests-46_pytest_+_7_vitest-10b981)](#testing--reproduction)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **RAG Arena** is a reproducible empirical study of RAG pipeline design choices—chunking, lexical and dense retrievers, rank/score fusion, cross-encoder reranking, contrastive and listwise fine-tuning, learned query routing, and perturbation-validated faithfulness—across **5 public benchmarks (105,465 documents · 3,643 test queries)**, paired with a **FastAPI + React** interactive explorer.

<p align="center">
  <img src="docs/screenshots/overview-paper.png" alt="RAG Arena Overview (Paper theme, 0% dimmer)" width="100%" />
</p>

<p align="center">
  <img src="docs/screenshots/scrub-chunking.gif" alt="Scrubbing chunk size in the Chunking Lab to inspect measured retrieval quality and split rates" width="48%" />
  &nbsp;
  <img src="docs/screenshots/rank-river-replay.gif" alt="Replaying the Query Inspector Rank River stage timeline across BM25, Dense, Fusion, and Rerank" width="48%" />
</p>

---

## Why This Project Exists

When teams build a RAG system, five architectural choices control retrieval quality, latency, and cost:

```text
  Query ──▶ [ Chunking ] ──▶ [ Retriever ] ──▶ [ Fusion ] ──▶ [ Reranker ] ──▶ [ Reader + Judge ]
               128..512        BM25 / Dense      RRF / Z-Score     M=20..100       Extractive / LLM
             (split risk)     (512-tok cap)     (weight skew)    (2x latency)     (distractor bias)
```

RAG Arena evaluates every stage under one controlled protocol:
- **No synthetic substitutes for headline results**: every number in this repository and UI is loaded from saved outputs in [`results/`](results/) and verified against [`artifacts/`](artifacts/) by automated parity tests (`tests/test_ui_v2_api.py`).
- **From-scratch evaluation & BM25**: retrieval metrics match `ranx==0.3.21` to machine precision (`<= 5.55e-17`) and our Okapi BM25 implementation matches `rank-bm25` to `< 1e-6`.
- **Negative results reported directly**: the study documents where equal-weight RRF degrades dense retrieval, where off-the-shelf rerankers reduce quality on specialized domains, how BM25-only hard negatives collapsed cross-encoder fine-tuning (`0.3901 -> 0.2016`), why lexical faithfulness judges fail (`71.5% FPR`), and where a zero-shot query router loses accuracy under long-document domain shift.

---

## Key Empirical Results (Generated from [`results/`](results/))

### 1. Master Retrieval Leaderboard (Macro Average Across All 5 Real Test Benchmarks)

| Rank | Pipeline | Family | Macro nDCG@10 | SciFact | FiQA | NFCorpus | HotpotQA | Qasper | Recall@10 | p95 Latency | Cost / 10k q | Pareto |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | **`hybrid_zscore_bge`** *(Best Overall & Quality)* | Hybrid | **0.5293** | **0.7352** | **0.4107** | 0.3652 | 0.8226 | 0.3129 | 0.5590 | 57.9 ms | \$0.0804 | Yes |
| 2 | `hybrid_minmax_bge` | Hybrid | 0.5270 | 0.7332 | 0.4098 | 0.3626 | 0.8189 | 0.3108 | 0.5540 | 57.8 ms | \$0.0802 | Yes |
| 3 | `hybrid_rrf_gte_rerank` | Reranked | 0.5265 | 0.6929 | 0.3887 | 0.3626 | **0.8473** | **0.3410** | **0.5615** | 115.2 ms | \$0.1600 | No |
| 4 | `hybrid_rrf_bge_rerank` | Reranked | 0.5260 | 0.6889 | 0.3885 | **0.3677** | 0.8452 | 0.3400 | 0.5597 | 119.0 ms | \$0.1653 | No |
| 6 | `optuna_best_hybrid` *(40-trial Dev TPE)* | Hybrid | 0.5201 | 0.7136 | 0.3863 | 0.3637 | 0.8205 | 0.3161 | 0.5464 | 57.8 ms | \$0.0802 | Yes |
| 9 | `hybrid_rrf_bge` | Hybrid | 0.5072 | 0.7107 | 0.3660 | 0.3541 | 0.8075 | 0.2977 | 0.5513 | 57.7 ms | \$0.0802 | No |
| 11 | `dense_bge_small` | Dense | 0.4917 | 0.7131 | 0.4030 | 0.3435 | 0.8235 | 0.1751 | 0.5179 | 48.3 ms | \$0.0671 | Yes |
| 16 | **`bm25_rm3`** *(Best Cheap <= 20 ms)* | Lexical | **0.4431** | 0.6776 | 0.2339 | 0.3324 | 0.6752 | 0.2966 | 0.4648 | **10.5 ms** | **\$0.0023** | Yes |
| 18 | `bm25_default` | Lexical | 0.4399 | 0.6725 | 0.2337 | 0.3227 | 0.6788 | 0.2917 | 0.4601 | 9.3 ms | \$0.0021 | No |
| 20 | `tfidf` | Lexical | 0.4155 | 0.6461 | 0.2155 | 0.3036 | 0.6540 | 0.2583 | 0.4395 | 7.6 ms | \$0.0017 | Yes |

### 2. Specialized Studies Summary

| Study | Headline Finding (Exact Numbers from `results/`) |
|---|---|
| **Configuration Importance** | Type-II ANOVA within-dataset variance: **`retriever` 15.9%** ($p=0.010$) > **`fusion` 9.3%** ($p=0.029$) > **`reranker` 6.1%** ($p=0.014$); 68.8% is dataset × retriever interaction. |
| **Long-Doc Chunking (Qasper)** | Chunking lifts `dense_bge_small` **+26.8%** (`0.1751 -> 0.2221`, `semantic_bge`); **`parent_child_128_512`** cuts evidence-split rate from **39.24%** (`fixed_128_o0`) to **0.02%** (`SpanR@10 = 0.2687`). |
| **3-Seed Fine-Tuning (FiQA)** | Bi-encoder MiniLM: `0.3686 -> 0.3897 ± 0.0028` (`+0.0211`); Listwise CE: `0.3901 -> 0.4002 ± 0.0035` (`+0.0101`) + positive transfer to HotpotQA (**`0.8534`**). BM25-only negs + BCE collapsed CE (`0.3901 -> 0.2016`). |
| **Learned Query Router** | On 3,643 pooled test queries, **Ridge ($\lambda=0.015$)** achieves **`0.5282`** vs best single `0.5179` (**+0.0103, $p=0.0010$**), closing **15.4%** of Oracle gap (`0.5850`) at **−37.7% latency** (`74.1 ms` vs `119.0 ms`). |
| **Judge Validation (400 cases)** | SummaC-ZS `nli-deberta-v3-small` validated (**AUC = `1.000`, F1 = `0.995`, FPR = `1.0%`**); lexical overlap baseline **rejected** (`FPR = 71.5%`, 100% false-accept on contradictions/swaps). |
| **End-to-End RAG** | HotpotQA (250q): `hybrid_rrf_bge_rerank` leads non-oracle (`EM=0.212`, `F1=0.3230`, `Faith=0.9633`, `HM=0.4838`), vs `oracle_gold_context` (`F1=0.4470`, exposing a **+38% distractor bottleneck**). |
| **Failure Atlas** | Stage-1 score geometry predicts query failure before generation at **5-fold CV ROC-AUC = `0.8387 ± 0.0113`**. |

---

## Feature Tour (Paper & Slate Themes)

All 10 screens run offline in self-contained **Demo Pack mode** (`artifacts/` is `4.29 MB`; committed text excerpts are restricted to CC BY-SA 4.0 HotpotQA and CC BY 4.0 Qasper). Every screen uses numbered `Fig. N` frames, hairline 1px rules, margin sidenotes, and `[Plot | Table]` fallbacks.

<table>
  <tr>
    <th>Screen &amp; Controls</th>
    <th>Paper Theme (Dimmer 0%, 1440×900)</th>
    <th>Slate Theme (Dimmer 100%, 1440×900)</th>
  </tr>
  <tr>
    <td><strong>1. Overview</strong><br/>7-step scrollytelling narrative driven by <code>artifacts/story.json</code> with a sticky chart, inline scrubbable numbers (chunk size, overlap, rerank depth), and a <em>Skip to data</em> link.</td>
    <td><img src="docs/screenshots/overview-paper.png" alt="Overview Paper" /></td>
    <td><img src="docs/screenshots/overview-slate.png" alt="Overview Slate" /></td>
  </tr>
  <tr>
    <td><strong>2. Arena</strong><br/>Sortable leaderboard with variable-font uncertainty numerals (95% CI width), <code>j/k</code> row navigation, <code>Space</code> peek panel, <code>1-9</code> comparison pairing, plus <strong>Constellation</strong> (MDS) and <strong>Rail Builder</strong> tabs.</td>
    <td><img src="docs/screenshots/arena-paper.png" alt="Arena Paper" /></td>
    <td><img src="docs/screenshots/arena-slate.png" alt="Arena Slate" /></td>
  </tr>
  <tr>
    <td><strong>3. Query Inspector</strong><br/>Virtualized query list with failure filters, HTML5 Canvas <strong>Rank River</strong> tracking gold evidence and drop points, <strong>Loupe Compare</strong> split divider, <strong>Latency Flame</strong> timeline, and <em>Pin to Board</em>.</td>
    <td><img src="docs/screenshots/inspector-paper.png" alt="Query Inspector Paper" /></td>
    <td><img src="docs/screenshots/inspector-slate.png" alt="Query Inspector Slate" /></td>
  </tr>
  <tr>
    <td><strong>4. Chunking Lab</strong><br/>Scrubbable chunk-size control with ghost trail, Qasper (CC BY 4.0) chunk-boundary viewer flagging intact vs. split gold spans, evidence-split curve, and a <code>d3-contour</code> Quality Landscape.</td>
    <td><img src="docs/screenshots/chunking-paper.png" alt="Chunking Lab Paper" /></td>
    <td><img src="docs/screenshots/chunking-slate.png" alt="Chunking Lab Slate" /></td>
  </tr>
  <tr>
    <td><strong>5. Trade-Offs</strong><br/>Topographic <code>d3-contour</code> Quality Landscape (evaluated dots, dashed <em>estimated</em> contours, Pareto ridge, draggable/keyboard probe), global Crossfilter controls, Type-II ANOVA, and ablations.</td>
    <td><img src="docs/screenshots/tradeoffs-paper.png" alt="Trade-Offs Paper" /></td>
    <td><img src="docs/screenshots/tradeoffs-slate.png" alt="Trade-Offs Slate" /></td>
  </tr>
  <tr>
    <td><strong>6. Router Lab</strong><br/>Live <code>POST /router/predict</code> on the committed 248 KB LightGBM router with scrubbable latency penalty λ, pooled Ridge vs. Oracle readout, 2D UMAP, feature importances, and LODO table.</td>
    <td><img src="docs/screenshots/router-paper.png" alt="Router Lab Paper" /></td>
    <td><img src="docs/screenshots/router-slate.png" alt="Router Lab Slate" /></td>
  </tr>
  <tr>
    <td><strong>7. Failure Atlas</strong><br/>Six-category failure distribution across 3,643 test queries, 0.8387 CV ROC-AUC predictor coefficients, and direct links into the Query Inspector.</td>
    <td><img src="docs/screenshots/failures-paper.png" alt="Failure Atlas Paper" /></td>
    <td><img src="docs/screenshots/failures-slate.png" alt="Failure Atlas Slate" /></td>
  </tr>
  <tr>
    <td><strong>8. Faithfulness Lab</strong><br/>400-case perturbation validation matrix (SummaC-ZS validated vs. lexical baseline rejected), end-to-end RAG metrics, and sentence-level claim support highlights.</td>
    <td><img src="docs/screenshots/faithfulness-paper.png" alt="Faithfulness Lab Paper" /></td>
    <td><img src="docs/screenshots/faithfulness-slate.png" alt="Faithfulness Lab Slate" /></td>
  </tr>
  <tr>
    <td><strong>9. Investigation Board</strong><br/>Infinite pan/zoom canvas for pinned queries, pipelines, and notes with draggable cards, labelled SVG connectors, minimap, Keyboard List fallback, MD/JSON/PNG export, and Undo-toast clear.</td>
    <td><img src="docs/screenshots/board-paper.png" alt="Investigation Board Paper" /></td>
    <td><img src="docs/screenshots/board-slate.png" alt="Investigation Board Slate" /></td>
  </tr>
  <tr>
    <td><strong>10. Methodology</strong><br/>Pre-registered selection rules, <code>ranx</code> and <code>rank-bm25</code> parity checks, metric definitions, dataset licences, and verified citations.</td>
    <td><img src="docs/screenshots/about-paper.png" alt="Methodology Paper" /></td>
    <td><img src="docs/screenshots/about-slate.png" alt="Methodology Slate" /></td>
  </tr>
</table>

### Interactive States & Responsive Mobile (`390×844`)

<table>
  <tr>
    <th>Scrollytelling Step (Overview)</th>
    <th>Theme Dimmer at 52% Mid Slate</th>
    <th>Command Palette (<code>Ctrl+K</code>)</th>
  </tr>
  <tr>
    <td><img src="docs/screenshots/state-scrollytelling-step.png" alt="Overview Scrollytelling Step" /></td>
    <td><img src="docs/screenshots/state-mid-dimmer.png" alt="Theme Dimmer at 52% Mid Slate" /></td>
    <td><img src="docs/screenshots/state-command-palette.png" alt="Command Palette Open" /></td>
  </tr>
  <tr>
    <th>Chunking Scrub (Qasper CC BY 4.0)</th>
    <th>Quality Landscape Probe (Trade-Offs)</th>
    <th>Pipeline Constellation MDS (Arena)</th>
  </tr>
  <tr>
    <td><img src="docs/screenshots/state-chunking-scrub.png" alt="Chunking Scrub" /></td>
    <td><img src="docs/screenshots/state-quality-landscape.png" alt="Quality Landscape with Probe" /></td>
    <td><img src="docs/screenshots/state-constellation.png" alt="Pipeline Constellation MDS" /></td>
  </tr>
  <tr>
    <th>Rank River Dropped Evidence (HotpotQA)</th>
    <th>Loupe Compare Divider (HotpotQA)</th>
    <th>Latency Flame View</th>
  </tr>
  <tr>
    <td><img src="docs/screenshots/state-rank-river-dropped.png" alt="Rank River Dropped Gold Evidence" /></td>
    <td><img src="docs/screenshots/state-loupe-compare.png" alt="Loupe Compare" /></td>
    <td><img src="docs/screenshots/state-latency-flame.png" alt="Latency Flame View" /></td>
  </tr>
  <tr>
    <th>Investigation Board (Connectors &amp; Minimap)</th>
    <th>Mobile Overview (Slate, 390×844)</th>
    <th>Mobile Arena (Paper, 390×844)</th>
  </tr>
  <tr>
    <td><img src="docs/screenshots/state-investigation-board.png" alt="Investigation Board Canvas" /></td>
    <td><img src="docs/screenshots/mobile-overview-slate.png" alt="Mobile Overview Slate" width="210" /></td>
    <td><img src="docs/screenshots/mobile-arena-paper.png" alt="Mobile Arena Paper" width="210" /></td>
  </tr>
</table>

---

## Interface Controls, Keyboard Shortcuts & Accessibility

### Key Controls
- **Scrubbable numbers (`<Scrub />`)**: Drag horizontally across any dotted numeric value (chunk size, overlap, rerank depth `M`, latency cap, router penalty `λ`) to step through evaluated configurations, or press `ArrowLeft`/`ArrowRight` (`Shift+Arrow` for larger steps) or double-click/`Enter` to type an exact value.
- **Continuous Theme Dimmer**: The top-bar slider interpolates surface and ink OKLCH tokens continuously between Paper (`0%`) and Slate (`100%`), clamping the polarity crossover around `50%` so body and secondary text remain at or above WCAG AA (`4.5:1`) contrast at every stop (verified across all 51 stops in `web/src/lib/__tests__/dimmer.test.ts`). Clicking the Sun or Moon icon jumps to either endpoint.
- **Uncertainty typography**: Metric numerals use the variable font `Roboto Flex` so narrower 95% confidence intervals render slightly heavier/tighter and wider intervals render lighter/more open, paired with a CI whisker and exact numeric bounds in text and `aria-label`.
- **Global Crossfilter (`ScopeStrip`)**: Clicking strategy chips or adjusting the Trade-Offs latency cap filters the Arena, Trade-Offs, and Router views simultaneously and shows removable constraint chips plus the count of queries in scope.
- **Stop Motion & static fallbacks**: The top-bar **Stop motion** button (also activated automatically when `prefers-reduced-motion: reduce` is set) halts transitions, ghost trails, and Rank River playback. Every chart and canvas view provides a `[Plot | Table]` toggle, and the Investigation Board includes a full **Keyboard List** view.

### Keyboard Shortcuts

| Shortcut | Scope | Action |
|---|---|---|
| `Ctrl+K` or `/` | Global | Open the Command Palette (fuzzy search + commands such as `compare bm25 hybrid on fiqa`, `set metric ndcg@10`, `export notebook`) |
| `?` | Global | Open or close the Keyboard Shortcut reference sheet |
| `j` / `k` | Arena & Query Inspector | Move focus down / up through rows |
| `Space` | Arena & Query Inspector | Toggle the anchored Peek panel for the focused row |
| `1` – `9` | Arena Leaderboard | Pair up to two pipelines for side-by-side comparison |
| `ArrowLeft` / `ArrowRight` | `<Scrub />`, Theme Dimmer, Loupe divider, Landscape probe | Step parameter or move divider/probe (`Shift+Arrow` for larger step) |
| `Enter` / Double-click | `<Scrub />` | Switch inline number to direct numeric input |
| `Escape` | Modals, Palette, Peek panel | Dismiss active overlay |

Full feature-to-fallback table and QA audit: [`docs/ux_decisions.md`](docs/ux_decisions.md) and [`docs/design_direction.md`](docs/design_direction.md).

---

## System Architecture

```mermaid
flowchart LR
  Data["5 Real Corpora\nBEIR + HotpotQA + Qasper"] --> Chunk["Chunking Engine\n10 Strategies + Span Audit"]
  Chunk --> Index["Indexes & Caches\nOwn BM25 · TF-IDF · 4 Bi-Encoders · FAISS"]
  Index --> Ret["First-Stage Retrieval\nExact Search + RM3"]
  Ret --> Fuse["Fusion\nRRF · Min-Max · Z-Score (Optuna)"]
  Fuse --> Rerank["Cross-Encoder Rerank\nBase + 3-Seed Listwise FT"]
  Rerank --> Router["Learned Query Router\nRidge · LightGBM · MLP"]
  Rerank --> Reader["Reader & Validated Judge\nRoBERTa-SQuAD2 / Gemini + SummaC-ZS NLI"]
  Reader --> Eval["From-Scratch Eval Library\nranx Parity + Bootstrap CIs + ANOVA + Failure Atlas"]
  Eval --> Art["Demo Pack (4.29 MB)\nexport_artifacts.py + export_ui_v2_artifacts.py"]
  Art --> API["FastAPI Backend (23 Endpoints)\nCore + /story /landscape /constellation /rail-grid /rank-flow /latency"]
  API --> UI["React + TypeScript UI\n10 Screens · Scrub · Palette · Rank River · Landscape · Board"]
```

---

## Datasets, Licences & Folder Tree

Raw corpora are **never committed** to Git (`data/raw/` is git-ignored). Run `.\.venv\Scripts\python.exe scripts\download_data.py` to download all five official public datasets:

| Dataset | Docs | Test Q | Source | Licence | Demo Pack Text |
|---|---:|---:|---|---|---|
| **BEIR SciFact** | 5,183 | 300 | Official HF `BeIR/scifact` + `scifact-qrels` | CC BY-NC 2.0 | IDs & scores only |
| **BEIR FiQA-2018** | 57,638 | 648 | Official HF `BeIR/fiqa` + `fiqa-qrels` | Mixed StackExchange | IDs & scores only |
| **BEIR NFCorpus** | 3,633 | 323 | Official HF `BeIR/nfcorpus` + `nfcorpus-qrels` | Academic Research Only | IDs & scores only |
| **HotpotQA** | 37,426 | 1,000 | Official HF `hotpotqa/hotpot_qa` (distractor) | **CC BY-SA 4.0** | Permitted w/ attribution |
| **Qasper v0.3** | 1,585 | 1,372 | Official Allen AI S3 release (`.tgz`) | **CC BY 4.0** | Permitted w/ attribution |

Expected local `data/raw/` tree after `scripts/download_data.py`:
```text
data/raw/
├── scifact/    (corpus.jsonl, queries.jsonl, qrels/{train,test}.tsv)
├── fiqa/       (corpus.jsonl, queries.jsonl, qrels/{train,dev,test}.tsv)
├── nfcorpus/   (corpus.jsonl, queries.jsonl, qrels/{train,dev,test}.tsv)
├── hotpotqa/   (hotpot_train_v1.1.json, hotpot_dev_distractor_v1.json)
└── qasper/     (qasper-train-v0.3.json, qasper-dev-v0.3.json, qasper-test-and-evaluator-v0.3.json)
```
Full audit figures & licensing notes: [`data/README.md`](data/README.md).

---

## Setup & Reproduction (Windows PowerShell)

### 1. Clone & Install

```powershell
git clone https://github.com/baranik-16/rag-arena-eval.git
Set-Location rag-arena-eval

# Python backend & ML environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# React frontend
Set-Location web
npm install
Set-Location ..
```

### 2. Run the Web App Immediately (Demo Pack Mode — No Raw Data Required)

Because `artifacts/` (`4.29 MB`) is committed, all 10 screens, the 23 API endpoints, and live `POST /router/predict` run immediately without downloading raw corpora:

```powershell
.\scripts\dev.ps1
```
Open **http://localhost:5173** (interactive OpenAPI docs at **http://127.0.0.1:8000/docs**; hidden design specimen at **http://localhost:5173/design**).

### 3. Optional Gemini API Key (Local Offline Fallback Built In)

Every retrieval, chunking, fine-tuning, routing, extractive QA (`deepset/roberta-base-squad2`), and validated NLI faithfulness (`cross-encoder/nli-deberta-v3-small`) experiment runs offline. To enable the optional cached Gemini generative reader and LLM judge:

```powershell
$env:GEMINI_API_KEY = "<your-google-ai-studio-key>"
# Or persist across terminals:
setx GEMINI_API_KEY "<your-google-ai-studio-key>"
```
Every LLM call is disk-cached (`llm_cache/`, git-ignored) with rate limiting, retries, and call caps documented in [`docs/decisions.md`](docs/decisions.md).

### 4. Testing & Reproduction

```powershell
# Fast smoke test (ruff + 46 pytest tests + 7 Vitest tests + ESLint + Vite build)
.\scripts\reproduce_all.ps1 -Quick

# Full end-to-end reproduction (downloads raw data, runs all experiments & exports v1 + v2 artifacts)
.\scripts\reproduce_all.ps1
```

---

## Repository Structure

```text
RAGArena/
├── api/                  # Typed FastAPI backend (23 endpoints: 17 core + 6 UI v2 endpoints)
├── artifacts/            # Self-contained 4.29 MB demo pack (metrics, queries, story, landscape, constellation, latency, rail_grid, 248 KB router)
├── configs/              # YAML experiment configs & versioned reader/judge prompts
├── data/                 # data/README.md (raw & processed git-ignored)
├── docs/                 # PROGRESS.md, decisions.md, design_direction.md, metrics_explained.md, ux_decisions.md, screenshots/
├── reports/              # REPORT.md, MODEL_CARD.md, model_selection.md, error_analysis.md
├── results/              # Committed CSV/JSON metrics & matplotlib figures for all phases
├── scripts/              # Experiment scripts, export_artifacts.py, export_ui_v2_artifacts.py, dev.ps1, reproduce_all.ps1, qa_verify.mjs, capture_screenshots.mjs
├── src/ragarena/         # Python library (data, chunking, retrieval, fusion, rerank, generation, evaluation, finetune, router, tuning, analysis, llm, utils)
├── tests/                # 46 pytest tests (ranx & BM25 parity, leakage guards, API, licence checks, UI v2 results parity)
└── web/                  # Vite + React 19 + TypeScript + Tailwind v4 frontend + 7 Vitest tests
```

---

## Documentation & Reports

- **Research Report**: [`reports/REPORT.md`](reports/REPORT.md)
- **Model Card**: [`reports/MODEL_CARD.md`](reports/MODEL_CARD.md)
- **Pre-Registered Selection Report**: [`reports/model_selection.md`](reports/model_selection.md)
- **Failure Taxonomy & Error Analysis**: [`reports/error_analysis.md`](reports/error_analysis.md)
- **Plain-Language Metrics & `ranx` Parity**: [`docs/metrics_explained.md`](docs/metrics_explained.md)
- **UI v2 Art Direction & Research Notes**: [`docs/design_direction.md`](docs/design_direction.md)
- **UI v2 Feature & Accessibility Matrix**: [`docs/ux_decisions.md`](docs/ux_decisions.md)
- **Pre-Registered Decisions Log**: [`docs/decisions.md`](docs/decisions.md)

---

## Limitations & Roadmap

- **Limitations**: Headline generation metrics use the offline `roberta-base-squad2` reader (optional Gemini provider is ready when `GEMINI_API_KEY` is set); fine-tuning focused on FiQA `train` to isolate in-domain vs. cross-domain transfer; zero-shot LODO routing degrades on unseen long-document corpora (`-0.0477` on Qasper).
- **Roadmap**: Multi-domain joint fine-tuning, late-interaction ColBERTv2/PLAID comparison, multi-hop iterative retrieval (IRCoT) to reduce HotpotQA's 22.3% partial-support failure mode, and corpus-length-aware query routing.

---

## Verified Citations

- **BEIR**: Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS Datasets & Benchmarks.
- **SciFact**: Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020.
- **FiQA-2018**: Maia et al. (2018), *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering*, WWW 2018.
- **NFCorpus**: Boteva et al. (2016), *A Full-Text Learning to Rank Dataset for Medical Information Retrieval*, ECIR 2016.
- **HotpotQA**: Yang et al. (2018), *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018.
- **Qasper**: Dasigi et al. (2021), *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers*, NAACL 2021.
- **BM25**: Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, FnTIR.
- **RRF**: Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009.
- **SummaC**: Laban et al. (2022), *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*, TACL 2022.
- **BGE**: Xiao et al. (2023), *C-Pack: Packaged Resources To Advance General Chinese Embedding*, arXiv:2309.07597.

---

## License & Author

Released under the [MIT License](LICENSE). Built by **Baranikumar**.
