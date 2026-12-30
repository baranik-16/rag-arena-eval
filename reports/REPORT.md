# RAG Arena: An Evaluation-First Empirical Study of Retrieval-Augmented Generation Pipelines

**Author**: Baranikumar  
**Repository**: <https://github.com/baranik-16/rag-arena-eval>  
**Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, CUDA 12.9), Python 3.12.10, PyTorch 2.14.1+cu126

---

## Abstract

Retrieval-Augmented Generation (RAG) architectures are frequently assembled by heuristic defaults—arbitrary 256-token chunking, unweighted Reciprocal Rank Fusion (RRF), off-the-shelf MS-MARCO cross-encoder reranking, and unvalidated LLM faithfulness judges. We present **RAG Arena**, a reproducible, evaluation-first empirical study across five public benchmarks spanning **105,465** real documents and **3,643** test queries: BEIR **SciFact**, **FiQA-2018**, and **NFCorpus**, **HotpotQA** (multi-hop distractor setting), and **Qasper v0.3** (full-text NLP papers averaging 3,723 tokens). Built atop a from-scratch evaluation and Okapi BM25 library validated to machine precision against `ranx==0.3.21` ($\max|\Delta| \le 5.55 \times 10^{-17}$) and `rank-bm25`, we compare 20 core retrieval pipelines, 10 chunking strategies, 3-seed fine-tuned bi- and cross-encoders, local end-to-end QA readers with a perturbation-validated faithfulness judge, and three learned query routers.

Our central findings challenge common RAG folklore:
1. **Dev-tuned z-score hybrid fusion (`hybrid_zscore_bge`, `0.5293` macro nDCG@10 at `57.9 ms` p95)** significantly outperforms both unweighted RRF (`0.5072`, $+0.0221$) and off-the-shelf MS-MARCO cross-encoder reranking (`0.5260` at `119.0 ms` p95)—delivering higher quality at **half the latency**.
2. **Retriever choice dominates design variance**: Type-II ANOVA across our factorial grid shows `retriever` explains **15.9%** ($p=0.010$) of within-dataset variance, outranking `fusion` (**9.3%**, $p=0.029$) and `reranker` (**6.1%**, $p=0.014$), while **68.8%** arises from dataset × retriever interaction.
3. **Chunking rescues dense retrieval on long papers, and parent-child eliminates evidence splitting**: On Qasper, chunking lifts `bge-small-en-v1.5` by **+26.8%** relative (`0.1751 → 0.2221`), while `parent_child_128_512` cuts gold evidence-span splitting from **39.24%** (`fixed_128_o0`) to **0.02%**.
4. **Negative-mining strategy makes or breaks reranker fine-tuning**: BM25-only hard negatives with BCE collapsed `ms-marco-MiniLM-L-6-v2` on FiQA (`0.3901 → 0.2016`), whereas dense-mined hard negatives (top-5 skipped) with listwise InfoNCE lifted FiQA to **`0.4002 ± 0.0035`** ($+0.0101$) and transferred positively to HotpotQA (**`0.8534`**, all-time best).
5. **Simple L2 routing beats always-reranking at 37.7% lower latency**: On 3,643 pooled test queries, a regularized Ridge utility router achieves **`0.5282`** nDCG@10 vs best single `0.5179` ($\Delta=+0.0103$, paired bootstrap $p=0.0010$) at `74.1 ms` mean latency—though leave-one-dataset-out (LODO) evaluation exposes a `-0.0477` generalization drop on unseen long-document corpora.
6. **Unvalidated faithfulness judges fail silently, and distractors—not unfaithfulness—bottleneck extractive RAG**: Sentence-level SummaC-ZS DeBERTa-v3-small achieves **AUC = `1.000`** (`FPR = 1.0%`) on a 400-case real perturbation benchmark while lexical overlap is rejected (`FPR = 71.5%`, 100% false-accept on contradictions). On HotpotQA, removing top-5 distractors (`oracle_gold_context`) boosts Token-F1 by **+38% relative** (`0.3230 → 0.4470`) despite `0.9633` faithfulness.

---

## 1. Introduction & Related Work

Current RAG pipelines combine multiple interacting stages: document chunking, lexical or dense first-stage retrieval (Robertson & Zaragoza, 2009; Karpukhin et al., 2020; Xiao et al., 2023), rank or score fusion (Cormack et al., 2009), cross-encoder reranking (Nogueira & Cho, 2019), and grounded answer extraction or generation (Lewis et al., 2020). Benchmark suites such as BEIR (Thakur et al., 2021) demonstrated that dense bi-encoders struggle under zero-shot domain shift relative to BM25, while multi-hop QA (HotpotQA; Yang et al., 2018) and long-document scientific QA (Qasper; Dasigi et al., 2021) expose failure modes invisible in single-passage retrieval.

Yet practitioner discussions rarely compare these levers under a unified, leak-free protocol with paired significance tests, latency/cost accounting, negative-result reporting, and validated faithfulness judges (Laban et al., 2022). RAG Arena addresses this gap as both a rigorous empirical benchmark and an interactive visual observatory.

---

## 2. Datasets & Corpus Audit

All five datasets are real public benchmarks downloaded from official Hugging Face mirrors and Allen AI S3 archives (`scripts/download_data.py`), audited in `results/audit/audit_summary.json`, and strictly excluded from Git (`data/raw/` is git-ignored).

| Dataset | Domain | Docs | Mean Tok (p95) | Train / Dev / Test Q | Avg Rel / Q | Multi-Rel % | Licence & Redistribution |
|---|---|---:|---:|---:|---:|---:|---|
| **BEIR SciFact** | Biomedical claims | 5,183 | 214.6 (356) | 688 / 121* / 300 | 1.13 | 7.7% | CC BY-NC 2.0 (IDs/scores only) |
| **BEIR FiQA-2018** | Personal finance | 57,638 | 132.9 (346) | 5,500 / 500 / 648 | 2.63 | 66.1% | Mixed StackExchange (IDs/scores only) |
| **BEIR NFCorpus** | Nutrition / medical | 3,633 | 233.8 (431) | 2,590 / 324 / 323 | 38.19 | 92.9% | Academic only (IDs/scores only) |
| **HotpotQA** | Multi-hop Wikipedia | 37,426 | 89.6 (185) | 2,000 / 1,000 / 1,000 | 2.00 | 100.0% | **CC BY-SA 4.0** (text permitted) |
| **Qasper v0.3** | Full-text NLP papers | 1,585 | 3,722.8 (6,878) | 2,322 / 945 / 1,372 | 1.00 | 0.0% | **CC BY 4.0** (text permitted) |

*\*SciFact ships without an official dev split; we carved 121 dev queries (15%, `seed=42`) from train before any tuning.*  
On Qasper, 15,353 gold evidence spans sit at a median relative document depth of **0.535**—far beyond the 512-token input window of standard bi-encoders.

---

## 3. Evaluation Protocol, Parity & Pre-Registered Rules

- **Strict Split Discipline**: All hyperparameters (BM25 $k_1, b$; fusion weights $\alpha$; rerank depth $M$; Optuna TPE 40-trial studies; fine-tuning LR/epochs; router models) are tuned exclusively on `dev` or `train`. Official `test` queries are touched once for final reporting. Three automated leakage tests (`tests/test_leakage.py`) verify zero overlap between test queries/gold passages and fine-tuning pairs.
- **From-Scratch Library & Parity**: `src/ragarena/evaluation/` implements Burges nDCG@k (graded & binary), Recall@k, MRR@k, MAP@k, Success@k, Full-Support Recall@k, Context Precision/Recall, SQuAD EM/Token-F1, bootstrap 95% CIs (2,000 resamples), and paired bootstrap / Wilcoxon signed-rank tests with Holm-Bonferroni correction. Parity against `ranx==0.3.21` across 11 metrics passed with $\max|\Delta| = 5.55 \times 10^{-17}$ on synthetic runs and `0.00` on real NFCorpus graded qrels (`results/eval_parity_report.json`). Our from-scratch `BM25Index` matched `rank-bm25` to `< 1e-6`.
- **Pre-Registered Selection Rules** (locked in `docs/decisions.md` in Phase 0):
  - **Best Overall**: Highest macro-averaged Test nDCG@10 with `p95 latency <= 150 ms`.
  - **Best Quality**: Highest macro-averaged Test nDCG@10 unconstrained.
  - **Best Cheap**: Highest macro-averaged Test nDCG@10 with `p95 latency <= 20 ms` and zero GPU encoding.
  - **Best End-to-End RAG**: Highest harmonic mean of Token-F1 and Validated NLI Faithfulness.

---

## 4. Retrieval Baselines, Fusion & Reranking Results

Macro-averaged results across all 5 test benchmarks (`results/leaderboard.csv`, `results/baselines.csv`, `results/fusion_rerank.csv`):

| Rank | Pipeline | Family | Macro nDCG@10 | SciFact | FiQA | NFCorpus | HotpotQA | Qasper | Recall@10 | p95 Latency | Cost / 10k q | Pareto |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | **`hybrid_zscore_bge`** | Hybrid | **0.5293** | **0.7352** | **0.4107** | 0.3652 | 0.8226 | 0.3129 | 0.5590 | 57.9 ms | \$0.0804 | Yes |
| 2 | `hybrid_minmax_bge` | Hybrid | 0.5270 | 0.7332 | 0.4098 | 0.3626 | 0.8189 | 0.3108 | 0.5540 | 57.8 ms | \$0.0802 | Yes |
| 3 | `hybrid_rrf_gte_rerank` | Reranked | 0.5265 | 0.6929 | 0.3887 | 0.3626 | **0.8473** | **0.3410** | **0.5615** | 115.2 ms | \$0.1600 | No |
| 4 | `hybrid_rrf_bge_rerank` | Reranked | 0.5260 | 0.6889 | 0.3885 | **0.3677** | 0.8452 | 0.3400 | 0.5597 | 119.0 ms | \$0.1653 | No |
| 6 | `optuna_best_hybrid` | Hybrid | 0.5201 | 0.7136 | 0.3863 | 0.3637 | 0.8205 | 0.3161 | 0.5464 | 57.8 ms | \$0.0802 | Yes |
| 9 | `hybrid_rrf_bge` | Hybrid | 0.5072 | 0.7107 | 0.3660 | 0.3541 | 0.8075 | 0.2977 | 0.5513 | 57.7 ms | \$0.0802 | No |
| 11 | `dense_bge_small` | Dense | 0.4917 | 0.7131 | 0.4030 | 0.3435 | 0.8235 | 0.1751 | 0.5179 | 48.3 ms | \$0.0671 | Yes |
| 13 | `dense_gte_small` | Dense | 0.4855 | 0.7069 | 0.3712 | 0.3401 | 0.8124 | 0.1970 | 0.5096 | 46.1 ms | \$0.0641 | No |
| 14 | `dense_e5_small` | Dense | 0.4807 | 0.6976 | 0.3484 | 0.3358 | 0.8414 | 0.1802 | 0.5059 | 49.0 ms | \$0.0680 | No |
| 16 | **`bm25_rm3`** | Lexical | **0.4431** | 0.6776 | 0.2339 | 0.3324 | 0.6752 | 0.2966 | 0.4648 | **10.5 ms** | **\$0.0023** | Yes |
| 17 | `bm25_tuned` | Lexical | 0.4423 | 0.6730 | 0.2337 | 0.3282 | 0.6812 | 0.2953 | 0.4614 | 9.3 ms | \$0.0021 | Yes |
| 18 | `bm25_default` | Lexical | 0.4399 | 0.6725 | 0.2337 | 0.3227 | 0.6788 | 0.2917 | 0.4601 | 9.3 ms | \$0.0021 | No |
| 20 | `tfidf` | Lexical | 0.4155 | 0.6461 | 0.2155 | 0.3036 | 0.6540 | 0.2583 | 0.4395 | 7.6 ms | \$0.0017 | Yes |

**Why Unweighted RRF and Off-the-Shelf Reranking Lose to Z-Score Fusion**:
- On FiQA, `dense_bge_small` (`0.4030`) beats `bm25_default` (`0.2337`) by +72% relative. Equal-weight RRF drags FiQA down to `0.3660` (`-0.0370`), whereas dev-tuned z-score fusion (`hybrid_zscore_bge`) learns dataset-appropriate weights and climbs to `0.4107`.
- Off-the-shelf `ms-marco-MiniLM-L-6-v2` delivers strong gains on Wikipedia-like HotpotQA (`0.8452`) and Qasper (`0.3400`), but *degrades* specialized scientific/financial rankings on SciFact (`0.7352 → 0.6889`) and FiQA (`0.4107 → 0.3885`). Deeper reranking (`M=100` vs `M=20`) further hurts SciFact & FiQA while tripling latency.
- **FAISS HNSW Ablation (FiQA, 57.6k docs)**: Exact brute-force search achieves `0.4030` in `4.28 ms`; FAISS HNSW `efSearch=128` preserves `0.3999` (`-0.0031`) at `0.70 ms` (**6.1× speedup**); `efSearch=32` runs in `0.22 ms` (**19.5×**) at `0.3878`.

---

## 5. Chunking Study & Evidence-Split Analysis

We evaluated 10 chunking strategies × 3 retrievers (`BM25`, `dense_bge_small`, `hybrid_rrf`) on full-text Qasper papers and the FiQA long-document slice (`>= 300 tokens`), measuring both document-level nDCG@10 (max-chunk aggregation), chunk-level Span Recall@10, and exact **Evidence-Split Rate** (fraction of gold spans lacking $\ge 90\%$ containment in any single chunk; `results/chunking/chunking_results.csv`):

| Strategy | Qasper BM25 | Qasper Dense BGE | Qasper Hybrid RRF | Hybrid SpanR@10 | Evidence-Split Rate |
|---|---:|---:|---:|---:|---:|
| Unchunked (baseline) | 0.2917 | 0.1751 | 0.2977 | — | — |
| `fixed_128_o0` | 0.2952 | 0.2145 | 0.2998 | 0.2244 | **39.24%** |
| `fixed_128_o20` | 0.2974 | 0.2197 | 0.3046 | 0.2449 | 26.41% |
| `fixed_256_o20` | 0.2986 | 0.2178 | 0.3059 | 0.2640 | 8.08% |
| `recursive_256` | **0.3002** | 0.2149 | 0.3052 | 0.2654 | 2.10% |
| `semantic_bge` | 0.2934 | **0.2221** | 0.3065 | 0.2602 | 3.74% |
| `fixed_512_o20` | 0.2977 | 0.2094 | 0.3048 | 0.2662 | 1.41% |
| **`parent_child_128_512`** | 0.2943 | 0.2156 | **0.3071** | **0.2687** | **0.02%** |

Chunking rescues dense BGE on Qasper by **+26.8%** relative (`0.1751 → 0.2221`), while `parent_child_128_512` combines small-chunk matching precision with 512-token parent context to virtually eliminate split evidence (`0.02%`). On FiQA long docs, `fixed_512_o20` beats `fixed_128_o20` for both BM25 (`0.4035` vs `0.3314`) and BGE (`0.5811` vs `0.5198`), showing optimal chunk size scales with passage coherence.

---

## 6. Fine-Tuning Bi-Encoder & Cross-Encoder (In-Domain vs. Cross-Domain)

Trained strictly on FiQA `train` qrels across **3 random seeds (`42, 1337, 2025`)** with zero test leakage (`tests/test_leakage.py`), using dense-mined hard negatives (`skip_top_n=5` to suppress false negatives) plus random negatives (`results/finetune.csv`):

| Model | FiQA (In-Domain) | SciFact (Cross) | NFCorpus (Cross) | HotpotQA (Cross) |
|---|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` (Off-the-shelf) | 0.3686 | 0.6486 | 0.3159 | 0.7209 |
| **`all-MiniLM-L6-v2` (Fine-Tuned, 3 seeds)** | **0.3897 ± 0.0028** (`+0.0211`) | 0.6449 (`-0.0037`) | 0.3077 (`-0.0082`) | 0.7096 (`-0.0113`) |
| `ms-marco-MiniLM-L-6-v2` (Off-the-shelf) | 0.3901 | 0.6889 | 0.3677 | 0.8492 |
| **`ms-marco-MiniLM-L-6-v2` (Listwise FT, 3 seeds)** | **0.4002 ± 0.0035** (`+0.0101`) | 0.6739 (`-0.0150`) | 0.3610 (`-0.0067`) | **0.8534** (`+0.0042`) |
| *Ablation: BM25-Neg + BCE Cross-Encoder* | *0.2016 (`-0.1885` collapse!)* | — | — | — |

**Critical Negative-Mining Discovery**: Initial BCE fine-tuning with BM25-only hard negatives collapsed FiQA nDCG@10 from `0.3901` to `0.2016` because the cross-encoder learned an inverted shortcut ("high lexical overlap = hard negative"). Replacing BM25 negatives with dense-mined hard negatives (`skip_top_n=5`) + listwise InfoNCE recovered `+0.1986` nDCG@10, beating off-the-shelf on FiQA AND setting a new best on HotpotQA (`0.8534`).

---

## 7. Learned Query Router & Cross-Dataset Generalization

We trained three multi-output utility routers (`Ridge`, `LightGBM`, `PyTorch 2-layer MLP`) on 2,890 pooled `dev` queries using 12 cheap text features, 11 first-stage BM25/Dense score-gap & Jaccard agreement features, and 24 PCA query-embedding coordinates, selecting among `{bm25_default, dense_bge_small, hybrid_zscore_bge, hybrid_rrf_bge_rerank}` via $\arg\max_s (\hat{q}_s - \lambda \cdot \tilde{\ell}_s)$ (`results/router/router_results.json`):

| Strategy / Router (3,643 Pooled Test Queries) | Test nDCG@10 (95% CI) | Δ vs Best Single ($p$-val) | Mean Latency | Savings vs Rerank |
|---|---:|---:|---:|---:|
| Best Single (`hybrid_rrf_bge_rerank`) | 0.5179 | — | 119.0 ms | 0.0% |
| **`Ridge` Utility Router ($\lambda=0.015$)** | **0.5282** `[0.5150, 0.5421]` | **+0.0103** ($p=0.0010$) | **74.1 ms** | **−37.7%** |
| `Ridge` Utility Router ($\lambda=0.0$) | 0.5280 `[0.5148, 0.5416]` | +0.0101 ($p=0.0005$) | 81.1 ms | −31.9% |
| `LightGBM` Utility Router ($\lambda=0.015$) | 0.5162 `[0.5028, 0.5296]` | −0.0016 ($p=0.5502$) | 66.9 ms | −43.8% |
| `MLP` Utility Router ($\lambda=0.0$) | 0.5169 `[0.5037, 0.5307]` | −0.0010 ($p=0.7171$) | 73.7 ms | −38.1% |
| `LightGBM` Text-Only ($\lambda=0.0$) | 0.5142 `[0.5014, 0.5275]` | −0.0037 ($p=0.1684$) | 81.8 ms | −31.2% |
| Per-Query Oracle (Upper Bound) | 0.5850 | +0.0671 | — | — |

- **Why Ridge Beat LightGBM & MLP**: Strong L2 regularization prevents overfitting noisy per-query nDCG targets across 47 continuous features, closing **15.4%** of the Oracle gap while cutting latency by **37.7%**. Stage-1 score dispersion (`dense_std`, `bm25_ratio_1_5`, `dense_gap_1_10`, `bm25_dense_jaccard_10`) dominates text-only features.
- **Honest Leave-One-Dataset-Out (LODO) Generalization**: Zero-shot routing stays near parity on SciFact (`-0.0021`), HotpotQA (`-0.0081`), FiQA (`-0.0146`), and NFCorpus (`-0.0191`) at 35–50% lower latency, but drops **`-0.0477`** on held-out Qasper because short-passage training data cannot teach long-document dense truncation.

---

## 8. Generation, Faithfulness & Judge Validation

Before reporting any faithfulness metric, we built a **400-case real-data perturbation suite** (200 faithful HotpotQA claims + 50 each of entity/number swap, direct contradiction, unsupported claim, and wrong passage; `results/judges/judge_validation.json`):
- **SummaC-ZS `cross-encoder/nli-deberta-v3-small`** (sentence-level max entailment): **AUC = `1.000`, F1 = `0.995`, FPR = `1.0%`** — **PASSED**. (Note: paragraph-level NLI previously collapsed to `neutral = 0.9994` / `20.5% TPR`, reproducing Laban et al., 2022.)
- **Lexical Overlap Baseline**: **FPR = `71.5%`** (100% false-accept on contradictions & entity swaps) — **REJECTED**.

End-to-end offline RAG (`deepset/roberta-base-squad2` reader, 250 HotpotQA + 150 Qasper queries; `results/generation/rag_eval.csv`):
- **HotpotQA**: `hybrid_rrf_bge_rerank` leads non-oracle (`Ctx R@5=0.818`, `EM=0.212`, `Token-F1=0.3230`, `Faith=0.9633`, `HM=0.4838`), vs `oracle_gold_context` (`EM=0.328`, `Token-F1=0.4470`). Lifting Context Recall@5 from `0.70` (`bm25_default`, `F1=0.3194`) to `0.83` (`hybrid_zscore_bge`, `F1=0.3104`) barely moved F1, whereas stripping distractors jumped F1 by **+38% relative**.
- **Qasper**: `chunked_recursive_256_hybrid` leads non-oracle (`F1=0.0669`, `HM=0.1252`) vs `oracle_gold_context` (`F1=0.2873`), exposing full-paper localization as the dominant bottleneck.

---

## 9. Configuration Importance, Selection & Failure Atlas

- **Type-II ANOVA (`results/leaderboard_detailed.json`)**: `retriever` (**15.9%**, $p=0.010$) > `fusion` (**9.3%**, $p=0.029$) > `reranker` (**6.1%**, $p=0.014$). On Qasper chunking, `retriever` explains **97.7%** and `chunk_size` **1.1%** ($p=0.016$).
- **Pre-Registered Winners** (`reports/model_selection.md`):
  - **Best Overall ($\le 150$ ms) & Best Quality**: `hybrid_zscore_bge` (`0.5293`, `57.9 ms` p95, `\$0.0804/10k q`).
  - **Best Cheap ($\le 20$ ms)**: `bm25_rm3` (`0.4431`, `10.5 ms` p95, `\$0.0023/10k q`, 35× cheaper).
  - **Best End-to-End RAG**: `hybrid_rrf_bge_rerank` on HotpotQA (`HM=0.4838`) & `chunked_recursive_256_hybrid` on Qasper (`HM=0.1252`).
- **Failure Atlas (`reports/error_analysis.md`)**: Across 3,643 test queries, `hybrid_zscore_bge` succeeds on **55.6%** (`hybrid_rrf_bge_rerank` **56.1%**, `bm25_default` **46.3%**). Signature failures are **multi-hop partial support** on HotpotQA (`22.3%`), **retrieval/ranking misses + 28.8% chunk-split queries** on Qasper, and **distractor-induced reader errors** (`10.0%` HotpotQA / `20.7%` Qasper QA sample) outweighing unfaithfulness (`2.8%` / `0.0%`). A 5-fold CV L2 logistic regression over stage-1 score features predicts query failure before generation with **ROC-AUC = `0.8387 ± 0.0113`**.

---

## 10. Limitations & Threats to Validity

1. **Extractive vs. Generative Readers**: Because `GEMINI_API_KEY` was not set in the offline benchmark environment, headline Phase 7 numbers reflect the local extractive reader (`roberta-base-squad2`). A cached Gemini provider (`src/ragarena/llm/provider.py`) is wired and ready when a key is supplied.
2. **Single-Domain Fine-Tuning**: Fine-tuning was conducted on FiQA `train` (5,500 queries) to cleanly test in-domain gains vs. cross-domain forgetting across 3 unseen domains; multi-domain joint fine-tuning remains future work.
3. **Router Features at Test Time**: Our strongest Ridge router uses cheap stage-1 BM25 + BGE score features (`~58 ms` base cost) to decide whether to invoke reranking (`+61 ms`), while our live Demo Pack widget uses the `248 KB` text-only LightGBM router (`0.5142` pooled) so it works offline without local corpora.
4. **Hardware Latency Dependence**: Latency numbers are measured on an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) with batch-1 query encoding; CPU-only deployments widen the lexical-vs-dense latency gap further.

---

## 11. Conclusion

RAG Arena demonstrates that disciplined measurement overturns default RAG intuitions: calibrated z-score hybrid fusion beats both unweighted RRF and off-the-shelf reranking at half the latency; retriever choice outweighs downstream knobs; parent-child chunking eliminates evidence splitting; negative-mining hygiene determines whether fine-tuning helps or catastrophically collapses; regularized stage-1 routing cuts latency by 37.7% while improving quality; and faithfulness judges must pass perturbation validation before their scores are trusted.

---

## Verified References

1. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
2. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR 2009.
3. Boteva, V., Gholipour, D., Sokolov, A., & Riezler, S. (2016). *A Full-Text Learning to Rank Dataset for Medical Information Retrieval* (NFCorpus). ECIR 2016.
4. Maia, M., Handschuh, S., Freitas, A., Davis, B., McDermott, R., Zarrouk, M., & Balahur, A. (2018). *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering* (FiQA). WWW 2018 Companion.
5. Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W., Salakhutdinov, R., & Manning, C. D. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*. EMNLP 2018.
6. Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT*. arXiv:1901.04085.
7. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering*. EMNLP 2020.
8. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
9. Wadden, D., et al. (2020). *Fact or Fiction: Verifying Scientific Claims* (SciFact). EMNLP 2020.
10. Dasigi, P., et al. (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* (Qasper). NAACL 2021.
11. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS Datasets & Benchmarks 2021.
12. Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*. TACL 2022.
13. Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding* (BGE). arXiv:2309.07597.
