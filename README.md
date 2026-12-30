# RAG Arena — Evaluation-First Observatory for Retrieval-Augmented Generation

**Most RAG pipelines are chosen on vibes. RAG Arena measures them.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS v4](https://img.shields.io/badge/Tailwind_CSS_v4-OKLCH-38BDF8?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Tests](https://img.shields.io/badge/pytest-44_passed-10b981)](#testing--reproduction)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **RAG Arena** is a rigorous, reproducible empirical study of RAG pipeline design choices—chunking, lexical & dense retrievers, rank/score fusion, cross-encoder reranking, contrastive & listwise fine-tuning, learned query routing, and perturbation-validated faithfulness—across **5 real public benchmarks (105,465 documents · 3,643 test queries)**, paired with a production-grade **FastAPI + React** interactive visual observatory.

<p align="center">
  <img src="docs/screenshots/overview-dark.png" alt="RAG Arena Overview (Dark Mode)" width="100%" />
</p>

<p align="center">
  <img src="docs/screenshots/dark-mode-wipe.gif" alt="View Transitions Circular Dark Mode Wipe" width="48%" />
  &nbsp;
  <img src="docs/screenshots/arena-resort.gif" alt="Animated Arena Leaderboard Re-Sorting" width="48%" />
</p>

---

## Why This Project Exists

When teams build a RAG system, five architectural knobs dominate quality, latency, and cost—yet almost every tutorial picks them by habit:

```text
  Query ──▶ [ Chunking ] ──▶ [ Retriever ] ──▶ [ Fusion ] ──▶ [ Reranker ] ──▶ [ Reader + Judge ]
               128..512        BM25 / Dense      RRF / Z-Score     M=20..100       Extractive / LLM
             (split risk!)    (512-tok cap!)   (weight skew!)   (2x latency!)    (distractor bias!)
```

RAG Arena treats every stage as a **measurable, controlled experiment**:
- **Zero synthetic substitutes** for headline results—every number comes from saved runs in [`results/`](results/).
- **From-scratch evaluation & BM25** verified to machine precision (`<= 5.55e-17`) against `ranx==0.3.21` and `rank-bm25`.
- **Honest negative reporting**: we show exactly where RRF hurts strong dense retrievers, where off-the-shelf rerankers hurt scientific/financial domains, how BM25-only hard negatives collapsed cross-encoder fine-tuning (`0.3901 → 0.2016`), why lexical faithfulness judges fail (`71.5% FPR`), and where a zero-shot query router struggles under long-document domain shift.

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
| **Long-Doc Chunking (Qasper)** | Chunking lifts `dense_bge_small` **+26.8%** (`0.1751 → 0.2221`, `semantic_bge`); **`parent_child_128_512`** cuts evidence-split rate from **39.24%** (`fixed_128_o0`) to **0.02%** (`SpanR@10 = 0.2687`). |
| **3-Seed Fine-Tuning (FiQA)** | Bi-encoder MiniLM: `0.3686 → 0.3897 ± 0.0028` (`+0.0211`); Listwise CE: `0.3901 → 0.4002 ± 0.0035` (`+0.0101`) + positive transfer to HotpotQA (**`0.8534`**). BM25-only negs + BCE collapsed CE (`0.3901 → 0.2016`). |
| **Learned Query Router** | On 3,643 pooled test queries, **Ridge ($\lambda=0.015$)** achieves **`0.5282`** vs best single `0.5179` (**+0.0103, $p=0.0010$**), closing **15.4%** of Oracle gap (`0.5850`) at **−37.7% latency** (`74.1 ms` vs `119.0 ms`). |
| **Judge Validation (400 cases)** | SummaC-ZS `nli-deberta-v3-small` validated (**AUC = `1.000`, F1 = `0.995`, FPR = `1.0%`**); lexical overlap baseline **rejected** (`FPR = 71.5%`, 100% false-accept on contradictions/swaps). |
| **End-to-End RAG** | HotpotQA (250q): `hybrid_rrf_bge_rerank` leads non-oracle (`EM=0.212`, `F1=0.3230`, `Faith=0.9633`, `HM=0.4838`), vs `oracle_gold_context` (`F1=0.4470`, exposing a **+38% distractor bottleneck**). |
| **Failure Atlas** | Stage-1 score geometry predicts query failure before generation at **5-fold CV ROC-AUC = `0.8387 ± 0.0113`**. |

---

## Visual Feature Tour (Light & Dark Mode)

Every screen works out-of-the-box in self-contained **Demo Pack mode** (`artifacts/` is `4.18 MB`, strictly licence-compliant).

<table>
  <tr>
    <th>Screen</th>
    <th>Light Mode (1440×900)</th>
    <th>Dark Mode (1440×900)</th>
  </tr>
  <tr>
    <td><strong>1. Overview</strong><br/>Decoded headline with italic <em>trust</em>, stat strip, 3 primary actions (Hick)</td>
    <td><img src="docs/screenshots/overview-light.png" alt="Overview Light" /></td>
    <td><img src="docs/screenshots/overview-dark.png" alt="Overview Dark" /></td>
  </tr>
  <tr>
    <td><strong>2. Arena (Hero)</strong><br/>Pill→skeleton handoff, animated re-sort, 95% CIs, Replay tournament</td>
    <td><img src="docs/screenshots/arena-light.png" alt="Arena Light" /></td>
    <td><img src="docs/screenshots/arena-dark.png" alt="Arena Dark" /></td>
  </tr>
  <tr>
    <td><strong>3. Query Inspector</strong><br/>Virtualized swipe list, D3 rank-flow diagram, expandable chunks</td>
    <td><img src="docs/screenshots/inspector-light.png" alt="Inspector Light" /></td>
    <td><img src="docs/screenshots/inspector-dark.png" alt="Inspector Dark" /></td>
  </tr>
  <tr>
    <td><strong>4. Chunking Lab</strong><br/>Rubber-band chunk-size slider, mask-revealed Qasper boundaries &amp; split rate</td>
    <td><img src="docs/screenshots/chunking-light.png" alt="Chunking Light" /></td>
    <td><img src="docs/screenshots/chunking-dark.png" alt="Chunking Dark" /></td>
  </tr>
  <tr>
    <td><strong>5. Trade-Offs</strong><br/>Interactive Pareto frontier, Type-II ANOVA importance &amp; ablations</td>
    <td><img src="docs/screenshots/tradeoffs-light.png" alt="Trade-Offs Light" /></td>
    <td><img src="docs/screenshots/tradeoffs-dark.png" alt="Trade-Offs Dark" /></td>
  </tr>
  <tr>
    <td><strong>6. Router Lab</strong><br/>Live <code>POST /router/predict</code>, 2D UMAP, feature importances &amp; LODO</td>
    <td><img src="docs/screenshots/router-light.png" alt="Router Light" /></td>
    <td><img src="docs/screenshots/router-dark.png" alt="Router Dark" /></td>
  </tr>
  <tr>
    <td><strong>7. Failure Atlas</strong><br/>6-mode failure taxonomy, 0.8387 AUC predictor &amp; click-through</td>
    <td><img src="docs/screenshots/failures-light.png" alt="Failure Atlas Light" /></td>
    <td><img src="docs/screenshots/failures-dark.png" alt="Failure Atlas Dark" /></td>
  </tr>
  <tr>
    <td><strong>8. Faithfulness Lab</strong><br/>400-case judge validation &amp; OKLCH claim-level trust highlighter</td>
    <td><img src="docs/screenshots/faithfulness-light.png" alt="Faithfulness Light" /></td>
    <td><img src="docs/screenshots/faithfulness-dark.png" alt="Faithfulness Dark" /></td>
  </tr>
  <tr>
    <td><strong>9. Notebook</strong><br/>Local persistent bookmarks, inline notes &amp; Hold-to-Confirm clear</td>
    <td><img src="docs/screenshots/notebook-light.png" alt="Notebook Light" /></td>
    <td><img src="docs/screenshots/notebook-dark.png" alt="Notebook Dark" /></td>
  </tr>
  <tr>
    <td><strong>10. About / Method</strong><br/>Pre-registered rules, <code>ranx</code> parity proof, licences &amp; citations</td>
    <td><img src="docs/screenshots/about-light.png" alt="About Light" /></td>
    <td><img src="docs/screenshots/about-dark.png" alt="About Dark" /></td>
  </tr>
</table>

### Interactive States & Responsive Mobile (`390×844`)

<table>
  <tr>
    <th>Head-to-Head In-Place Compare</th>
    <th>Stage-the-Focus Failure Inspection</th>
    <th>Mobile Overview (Dark)</th>
    <th>Mobile Arena (Light)</th>
  </tr>
  <tr>
    <td><img src="docs/screenshots/arena-compare-dark.png" alt="Arena Compare" /></td>
    <td><img src="docs/screenshots/inspector-stage-focus-dark.png" alt="Stage the Focus" /></td>
    <td><img src="docs/screenshots/mobile-overview-dark.png" alt="Mobile Overview" width="190" /></td>
    <td><img src="docs/screenshots/mobile-arena-light.png" alt="Mobile Arena" width="190" /></td>
  </tr>
</table>

---

## Design Concept & UX Craft

RAG Arena is designed as an **observability instrument**, not a notebook:
- **OKLCH Strategy Palette**: Each strategy family owns a perceptually distinct OKLCH hue paired with a unique `1.75`-stroke icon (`Lexical` amber-search, `Dense` cobalt-cpu, `Hybrid` emerald-merge, `Reranked` violet-layers, `Fine-Tuned` crimson-flame, `Routed` cyan-compass).
- **Colour-Blind-Safe Evidence**: Found evidence is bright/solid with a check icon; missed/split evidence pairs a diagonal CSS hatch (`.evidence-missed-hatch`) with a cross icon.
- **Trust Heat Scale**: Faithfulness scores interpolate `in oklch` from crimson (`<0.5`) through amber to emerald (`>=0.8`).
- **Mandatory Dark Mode Wipe**: Clicking the top-bar theme toggle invokes `document.startViewTransition()` with a circular `clip-path` expanding from the toggle center to the farthest viewport corner (`650 ms`), with zero-FOUC boot in `web/index.html` and a `150 ms` fade fallback for reduced motion.
- Full technique-to-component mapping and Fitts/Hick/Doherty audit: [`docs/ux_decisions.md`](docs/ux_decisions.md).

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
  Eval --> Art["Demo Pack (4.18 MB)\nartifacts/ (CC-text only)"]
  Art --> API["FastAPI Backend\n17 Typed Endpoints + Live Router/Retrieve"]
  API --> UI["React + Tailwind v4 UI\n10 Screens · OKLCH · Dark Mode Wipe"]
```

---

## Datasets, Licences & Folder Tree

Raw corpora are **never committed** to Git (`data/raw/` is git-ignored). Run `.\.venv\Scripts\python.exe scripts\download_data.py` to fetch all five official public datasets automatically:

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

### 2. Run the Web App Immediately (Demo Pack Mode — No Raw Data Required!)

Because `artifacts/` (`4.18 MB`) is committed, the entire 10-screen UI + live `POST /router/predict` works immediately:

```powershell
.\scripts\dev.ps1
```
Then open **http://localhost:5173** (API docs at **http://127.0.0.1:8000/docs**).

### 3. Optional Gemini API Key (Local Offline Fallback Built In)

Every retrieval, chunking, fine-tuning, routing, extractive QA (`deepset/roberta-base-squad2`), and validated NLI faithfulness (`cross-encoder/nli-deberta-v3-small`) experiment runs **100% offline**. To enable the optional cached Gemini generative reader & LLM judge:

```powershell
$env:GEMINI_API_KEY = "<your-google-ai-studio-key>"
# Or persist across terminals:
setx GEMINI_API_KEY "<your-google-ai-studio-key>"
```
Every LLM call is disk-cached (`llm_cache/`, git-ignored) with rate limiting, retries, and call caps documented in [`docs/decisions.md`](docs/decisions.md).

### 4. Testing & Full Reproduction

```powershell
# Fast smoke test (ruff + all 44 pytest tests + frontend lint & build)
.\scripts\reproduce_all.ps1 -Quick

# Full end-to-end reproduction of Phases 1-11 (downloads raw data, runs all experiments & exports artifacts)
.\scripts\reproduce_all.ps1
```

---

## Repository Structure

```text
RAGArena/
├── api/                  # Typed FastAPI backend (17 endpoints, live router & retrieval)
├── artifacts/            # Self-contained 4.18 MB licence-compliant demo pack + 248 KB router
├── configs/              # YAML experiment configs & versioned reader/judge prompts
├── data/                 # data/README.md (raw & processed git-ignored)
├── docs/                 # PROGRESS.md, decisions.md, metrics_explained.md, ux_decisions.md, screenshots/
├── reports/              # REPORT.md (research paper), MODEL_CARD.md, model_selection.md, error_analysis.md
├── results/              # Committed CSV/JSON metrics & matplotlib figures for all phases
├── scripts/              # Reproducible phase scripts, export_artifacts.py, dev.ps1, reproduce_all.ps1, QA/screenshot scripts
├── src/ragarena/         # Modular Python library (data, chunking, retrieval, fusion, rerank, generation, evaluation, finetune, router, tuning, analysis, llm, utils)
├── tests/                # 44 pytest tests (ranx & BM25 parity, leakage guards, API, licence checks)
└── web/                  # Vite + React 19 + TypeScript + Tailwind v4 OKLCH frontend
```

---

## Documentation & Reports

- **Research-Style Paper**: [`reports/REPORT.md`](reports/REPORT.md)
- **Model Card**: [`reports/MODEL_CARD.md`](reports/MODEL_CARD.md)
- **Pre-Registered Selection Report**: [`reports/model_selection.md`](reports/model_selection.md)
- **Failure Taxonomy & Error Analysis**: [`reports/error_analysis.md`](reports/error_analysis.md)
- **Plain-Language Metrics & `ranx` Parity**: [`docs/metrics_explained.md`](docs/metrics_explained.md)
- **UX/UI Craft & Laws Audit**: [`docs/ux_decisions.md`](docs/ux_decisions.md)
- **Pre-Registered Decisions Log**: [`docs/decisions.md`](docs/decisions.md)

---

## Limitations & Roadmap

- **Limitations**: Headline generation metrics use the offline `roberta-base-squad2` reader (optional Gemini provider is ready when `GEMINI_API_KEY` is set); fine-tuning focused on FiQA `train` to isolate in-domain vs. cross-domain transfer; zero-shot LODO routing degrades on unseen long-document corpora (`-0.0477` on Qasper).
- **Roadmap**: Multi-domain joint fine-tuning, late-interaction ColBERTv2/PLAID comparison, multi-hop iterative retrieval (IRCoT) to close HotpotQA's 22.3% partial-support failure mode, and corpus-length-aware query routing.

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

Released under the [MIT License](LICENSE). Built by **Baranikumar** as an evaluation-first AI/ML portfolio study.
