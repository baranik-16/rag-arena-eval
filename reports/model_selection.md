# RAG Arena — Model Selection & Trade-Off Analysis

All selections below strictly apply the **pre-registered selection rules** committed in [`docs/decisions.md`](../docs/decisions.md) before any test evaluation was executed. Every number is computed directly from saved outputs in `results/leaderboard.csv` and `results/generation/rag_eval.csv`.

---

## 1. Pre-Registered Pipeline Selections

| Category | Pre-Registered Rule | Selected Pipeline | Headline Metric | Latency / Cost |
|---|---|---|---|---|
| **Best Overall (Latency-Constrained)** | Highest macro `nDCG@10` (5 datasets) with p95 ≤ 150 ms | **`hybrid_zscore_bge`** (hybrid) | **nDCG@10 = 0.5293** (R@10 = 0.5590) | 57.9 ms p95 / $0.0804 per 10k q |
| **Best Quality (Unconstrained)** | Highest macro `nDCG@10` (5 datasets) overall | **`hybrid_zscore_bge`** (hybrid) | **nDCG@10 = 0.5293** (R@10 = 0.5590) | 57.9 ms p95 / $0.0804 per 10k q |
| **Best Cheap / Low-Latency** | Highest macro `nDCG@10` with p95 ≤ 20 ms | **`bm25_rm3`** (lexical) | **nDCG@10 = 0.4431** (R@10 = 0.4837) | 10.5 ms p95 / $0.0023 per 10k q |
| **Best End-to-End RAG (HotpotQA)** | Highest composite HM(Token-F1, Validated Faithfulness) | **`hybrid_rrf_bge_rerank`** | **HM = 0.4838** (F1 = 0.3230, Faith = 0.9633) | Extractive local reader (`roberta-base-squad2`) |
| **Best End-to-End RAG (Qasper)** | Highest composite HM(Token-F1, Validated Faithfulness) | **`chunked_recursive_256_hybrid`** | **HM = 0.1252** (F1 = 0.0669, Faith = 0.9750) | Chunked recursive-256 + Hybrid RRF |

---

## 2. Optuna Dev-Only Tuning Summary (40 Trials, TPE + MedianPruner)

- **Global Hybrid Study (`hybrid_macro_s42`)**: Best macro dev `nDCG@10 = 0.5255` with locked params `{'encoder': 'dense_bge_small', 'fusion': 'zscore', 'alpha_bm25': 0.3853236785990686}`. Evaluated zero-touch on all 5 test splits as `optuna_best_hybrid`.
- **BM25 Continuous Study (`bm25_scifact_s42`)**: Best SciFact dev `nDCG@10 = 0.7270` with `{'k1': 0.8141, 'b': 0.9992}`.

---

## 3. Configuration Importance: Which Design Knobs Actually Matter?

Type-II ANOVA variance decomposition over the 5-dataset factorial grid ($N = 85$ configurations, $R^2 = 0.9736$):

| Design Knob | Within-Dataset Variance Explained ($\eta^2$) | Partial $\eta^2$ | F-Statistic | p-Value |
|---|---:|---:|---:|---:|
| `retriever` | **15.9%** | 0.187 | 3.27 | 0.01022 |
| `fusion` | **9.3%** | 0.119 | 3.20 | 0.02851 |
| `reranker` | **6.1%** | 0.081 | 6.28 | 0.01448 |

**Takeaway**: Controlling for corpus difficulty (which accounts for 96.1% of raw score variance), **hybrid fusion** and **retriever backbone choice** explain the overwhelming majority of within-dataset retrieval variance, while adding an off-the-shelf MS-MARCO cross-encoder explains a smaller marginal share at 2x–3x latency. On Qasper's fixed-window chunking factorial ($R^2 = 0.9892$), retriever choice explains **97.7%** of variance (BM25 vs dense on technical NLP terminology), followed by chunk size and overlap (whose largest impact is on **evidence-split rate** and **span recall** rather than coarse doc-level nDCG@10).

---

## 4. Full Macro-Averaged Leaderboard & Pareto Frontier

| Pipeline | Family | Macro nDCG@10 | Macro R@10 | Mean p95 (ms) | Est. USD / 10k q | Pareto? |
|---|---|---:|---:|---:|---:|:---:|
| `hybrid_zscore_bge` | hybrid | **0.5293** | 0.5590 | 57.9 | $0.0804 | Yes |
| `hybrid_minmax_bge` | hybrid | **0.5271** | 0.5540 | 57.8 | $0.0802 | Yes |
| `hybrid_rrf_gte_rerank` | reranked | **0.5265** | 0.5615 | 115.2 | $0.1600 | No |
| `hybrid_rrf_bge_rerank` | reranked | **0.5261** | 0.5597 | 119.0 | $0.1653 | No |
| `hybrid_rrf_e5_rerank` | reranked | **0.5258** | 0.5597 | 149.6 | $0.2077 | No |
| `optuna_best_hybrid` | hybrid | **0.5201** | 0.5464 | 57.8 | $0.0802 | Yes |
| `dense_bge_rerank` | reranked | **0.5142** | 0.5371 | 142.0 | $0.1972 | No |
| `hybrid_rrf_e5` | hybrid | **0.5085** | 0.5524 | 59.2 | $0.0822 | No |
| `hybrid_rrf_bge` | hybrid | **0.5072** | 0.5507 | 57.7 | $0.0802 | Yes |
| `hybrid_rrf_gte` | hybrid | **0.5038** | 0.5480 | 49.7 | $0.0691 | Yes |
| `bm25_rerank` | reranked | **0.4945** | 0.5154 | 70.7 | $0.0982 | No |
| `dense_bge_small` | dense | **0.4917** | 0.5135 | 48.3 | $0.0671 | Yes |
| `hybrid_rrf_minilm` | hybrid | **0.4879** | 0.5355 | 41.7 | $0.0578 | Yes |
| `dense_gte_small` | dense | **0.4855** | 0.5078 | 40.3 | $0.0559 | Yes |
| `dense_e5_small` | dense | **0.4807** | 0.5110 | 49.7 | $0.0691 | No |
| `bm25_rm3` | lexical | **0.4431** | 0.4837 | 10.5 | $0.0023 | Yes |
| `bm25_tuned` | lexical | **0.4423** | 0.4816 | 10.2 | $0.0023 | Yes |
| `bm25_default` | lexical | **0.4399** | 0.4803 | 9.3 | $0.0021 | Yes |
| `dense_minilm` | dense | **0.4374** | 0.4690 | 32.2 | $0.0448 | No |
| `tfidf` | lexical | **0.4155** | 0.4678 | 26.1 | $0.0058 | No |
