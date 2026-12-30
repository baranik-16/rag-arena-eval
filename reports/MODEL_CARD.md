# RAG Arena — Model Card

This Model Card documents the models trained and serialized as part of **RAG Arena**:
1. **Fine-Tuned Bi-Encoder**: `sentence-transformers/all-MiniLM-L6-v2` fine-tuned on BEIR FiQA-2018 `train` (3 seeds: `42, 1337, 2025`; local checkpoints in `data/processed/checkpoints/`, git-ignored >50 MB, reproducible via `scripts/run_finetune.py`).
2. **Fine-Tuned Listwise Cross-Encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2` fine-tuned on BEIR FiQA-2018 `train` (3 seeds: `42, 1337, 2025`; reproducible via `scripts/run_finetune.py`).
3. **Learned Query Router** (`artifacts/router_model.joblib`, **248 KB**, committed): Multi-output utility predictor (`LightGBM` text-only for Demo Pack inference; plus full stage-1 `Ridge` and `LightGBM` routers evaluated in `results/router/`).

---

## 1. Intended Use

- **Primary Intended Use**: Academic and engineering evaluation of domain adaptation, cross-domain forgetting, negative-mining hygiene, and adaptive latency-aware strategy selection in RAG retrieval pipelines.
- **Out-of-Scope Uses**: Production medical, financial, or legal advice without human verification. The fine-tuned FiQA models are trained on personal-finance Q&A forum text and are not financial advisors; NFCorpus/SciFact evaluations are strictly research IR benchmarks.

---

## 2. Training Data & Leakage Safeguards

| Artifact | Training Split | Negative Mining / Targets | Zero-Leakage Guarantee |
|---|---|---|---|
| Fine-Tuned Bi-Encoder | FiQA `train` (5,500 queries) | Dense-mined hard negatives (`skip_top_n=5`) + in-batch InfoNCE | Enforced by `tests/test_leakage.py` (0 test queries, 0 test-only gold docs) |
| Fine-Tuned Cross-Encoder | FiQA `train` (5,500 queries) | 1 positive + dense-mined hard negs (`skip_top_n=5`) + 1 random neg; Listwise InfoNCE | Enforced by `tests/test_leakage.py` |
| Query Routers | Pooled `dev` (2,890 queries across 5 benchmarks) | Per-query nDCG@10 utilities for `{bm25_default, dense_bge_small, hybrid_zscore_bge, hybrid_rrf_bge_rerank}` | Strict `dev`-only fitting; evaluated on 3,643 unseen `test` queries + Leave-One-Dataset-Out |

---

## 3. Evaluation Metrics (From Saved `results/`)

### Fine-Tuned Models (3-Seed Mean ± Std, Test nDCG@10)
| Model | FiQA (In-Domain) | SciFact (Cross) | NFCorpus (Cross) | HotpotQA (Cross) |
|---|---:|---:|---:|---:|
| Base `all-MiniLM-L6-v2` | 0.3686 | 0.6486 | 0.3159 | 0.7209 |
| **FT `all-MiniLM-L6-v2`** | **0.3897 ± 0.0028** | 0.6449 | 0.3077 | 0.7096 |
| Base `ms-marco-MiniLM-L-6-v2` | 0.3901 | 0.6889 | 0.3677 | 0.8492 |
| **FT Listwise `ms-marco-MiniLM-L-6-v2`** | **0.4002 ± 0.0035** | 0.6739 | 0.3610 | **0.8534** |

### Query Routers (3,643 Pooled Test Queries)
| Router | Pooled Test nDCG@10 | Δ vs Best Single (`0.5179`) | Mean Latency | Latency Savings vs Rerank |
|---|---:|---:|---:|---:|
| **Ridge Utility ($\lambda=0.015$, stage-1 features)** | **0.5282** | **+0.0103** ($p=0.0010$) | 74.1 ms | **−37.7%** |
| LightGBM Utility ($\lambda=0.015$, stage-1 features) | 0.5162 | −0.0016 ($p=0.5502$) | 66.9 ms | −43.8% |
| LightGBM Text-Only (`artifacts/router_model.joblib`, $\lambda=0.0$) | 0.5142 | −0.0037 ($p=0.1684$) | 81.8 ms | −31.2% |

---

## 4. Known Limitations & Failure Modes

1. **Cross-Domain Forgetting**: Fine-tuning on financial QA slightly degrades biomedical retrieval (`SciFact -0.0150`, `NFCorpus -0.0067` for the fine-tuned cross-encoder; `-0.0037` to `-0.0113` for the fine-tuned bi-encoder).
2. **Negative-Mining Sensitivity**: BM25-only hard negatives with BCE caused severe collapse (`0.3901 → 0.2016`); re-training on other domains must preserve dense mining with top-$k$ false-negative skipping.
3. **Router Domain Shift (LODO)**: Zero-shot routing degrades by `-0.0477` nDCG@10 on unseen long-document corpora (Qasper) when trained only on short-passage corpora, because text-level features alone cannot observe corpus document-length distributions.
4. **English-Only Scope**: All underlying encoders, datasets, and tokenizers are English-only.

---

## 5. Ethics, Licensing & Redistribution

- **Code & Model Weights**: Released under the MIT License (`LICENSE`). Base model weights remain subject to their upstream Hugging Face licenses (Apache-2.0 for MiniLM/MS-MARCO/BGE).
- **Data Licences**: Raw corpora are never redistributed. Committed `/artifacts` contain text excerpts **only** for CC BY-SA 4.0 (HotpotQA) and CC BY 4.0 (Qasper), enforced by automated tests in `tests/test_api.py`.
