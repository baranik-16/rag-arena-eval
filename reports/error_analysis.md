# RAG Arena — Error Analysis & Failure Atlas (Phase 10)

## 1. Taxonomy & Classification Rules

Every test query across the 5 benchmarks (**3,643** pooled test queries) is classified into a mutually exclusive primary failure mode reflecting the **first stage in the RAG pipeline where evidence or grounding broke down**:

| Priority | Category | Deterministic Rule |
|---:|---|---|
| 1 | `retrieval_miss` | Zero gold documents appear anywhere in top-100 retrieved results. |
| 2 | `ranking_miss` | At least 1 gold document is in top-100, but 0 appear in top-10. |
| 3 | `multihop_partial` | HotpotQA multi-hop query where 1 of 2 supporting paragraphs reaches top-10 (`0 < hits@10 < |gold|`). |
| 4 | `unfaithful_generation` | QA subset (250 HotpotQA + 150 Qasper): gold in top-10, validated SummaC-ZS NLI score `< 0.50`. |
| 5 | `distractor_error` | QA subset: gold in top-5 and faithful (`>= 0.50`), yet reader `token_f1 < 0.30` with non-gold citation or oracle gap `>= 0.25`. |
| 6 | `chunk_boundary_split` | Qasper: gold paper in top-10, and at least one gold evidence span is cut across `fixed_256_o20` chunk boundaries. |
| 7 | `success` | Gold evidence retrieved in top-10 (full support on multi-hop) with no downstream failure triggered. |

## 2. Pooled Failure Distribution Across Headline Pipelines (3,643 Test Queries)

| Pipeline | Success | Retrieval Miss | Ranking Miss | Multi-Hop Partial | Chunk Split | Distractor Error* | Unfaithful* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25_default` | 1685 (46.3%) | 877 (24.1%) | 491 (13.5%) | 382 (10.5%) | 158 (4.3%) | 45 (1.2%) | 5 (0.1%) |
| `dense_bge_small` | 1816 (49.8%) | 962 (26.4%) | 445 (12.2%) | 250 (6.9%) | 119 (3.3%) | 43 (1.2%) | 8 (0.2%) |
| `hybrid_zscore_bge` | 2026 (55.6%) | 723 (19.8%) | 438 (12.0%) | 223 (6.1%) | 170 (4.7%) | 56 (1.5%) | 7 (0.2%) |
| `hybrid_rrf_bge_rerank` | 2042 (56.1%) | 741 (20.3%) | 380 (10.4%) | 224 (6.1%) | 185 (5.1%) | 64 (1.8%) | 7 (0.2%) |
| `optuna_best_hybrid` | 1971 (54.1%) | 745 (20.5%) | 491 (13.5%) | 223 (6.1%) | 154 (4.2%) | 51 (1.4%) | 8 (0.2%) |

*Note*: `distractor_error` and `unfaithful_generation` are directly measured on the 400-query Phase 7 QA sample (250 HotpotQA + 150 Qasper); their dedicated QA-sample rates are reported in Section 4 below.

## 3. Per-Dataset Failure Profile (`hybrid_zscore_bge` — Best Overall Pipeline)

| Dataset | Queries | Success | Retrieval Miss | Ranking Miss | Multi-Hop Partial | Chunk Split | Distractor Error | Unfaithful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scifact` | 300 | 263 (87.7%) | 10 (3.3%) | 27 (9.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `fiqa` | 648 | 442 (68.2%) | 91 (14.0%) | 115 (17.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `nfcorpus` | 323 | 235 (72.8%) | 48 (14.9%) | 40 (12.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `hotpotqa` | 1000 | 742 (74.2%) | 0 (0.0%) | 3 (0.3%) | 223 (22.3%) | 0 (0.0%) | 25 (2.5%) | 7 (0.7%) |
| `qasper` | 1372 | 344 (25.1%) | 574 (41.8%) | 253 (18.4%) | 0 (0.0%) | 170 (12.4%) | 31 (2.3%) | 0 (0.0%) |

## 4. End-to-End QA Sample Breakdown (250 HotpotQA + 150 Qasper Queries)

| Dataset | Pipeline | Sample N | Distractor Error | Unfaithful Gen | Retrieval/Rank/Partial Failure |
|---|---|---:|---:|---:|---:|
| `hotpotqa` | `bm25_default` | 250 | 15 (6.0%) | 5 (2.0%) | 96 (38.4%) |
| `hotpotqa` | `dense_bge_small` | 250 | 23 (9.2%) | 7 (2.8%) | 69 (27.6%) |
| `hotpotqa` | `hybrid_zscore_bge` | 250 | 25 (10.0%) | 7 (2.8%) | 61 (24.4%) |
| `hotpotqa` | `hybrid_rrf_bge_rerank` | 250 | 27 (10.8%) | 7 (2.8%) | 62 (24.8%) |
| `hotpotqa` | `optuna_best_hybrid` | 250 | 25 (10.0%) | 7 (2.8%) | 60 (24.0%) |
| `hotpotqa` | `finetuned_hybrid_ce` | 250 | 28 (11.2%) | 10 (4.0%) | 58 (23.2%) |
| `qasper` | `bm25_default` | 150 | 30 (20.0%) | 0 (0.0%) | 92 (61.3%) |
| `qasper` | `dense_bge_small` | 150 | 20 (13.3%) | 1 (0.7%) | 110 (73.3%) |
| `qasper` | `hybrid_zscore_bge` | 150 | 31 (20.7%) | 0 (0.0%) | 91 (60.7%) |
| `qasper` | `hybrid_rrf_bge_rerank` | 150 | 37 (24.7%) | 0 (0.0%) | 89 (59.3%) |
| `qasper` | `optuna_best_hybrid` | 150 | 26 (17.3%) | 1 (0.7%) | 100 (66.7%) |
| `qasper` | `chunked_recursive_256_hybrid` | 150 | 28 (18.7%) | 0 (0.0%) | 91 (60.7%) |

## 5. Which Query Features Predict Failure?

A 5-fold cross-validated standardized L2 Logistic Regression predicting `failure` (`category != 'success'`) on `hybrid_zscore_bge` achieves **ROC-AUC = 0.8387 ± 0.0113** (base failure rate = 44.4% across 3,643 queries).

| Feature | Std. Log-Odds | Odds Ratio | Correlation | Effect |
|---|---:|---:|---:|---|
| `n_gold_docs` | -1.1308 | 0.323 | -0.1139 | reduces_failure |
| `bm25_top1` | -1.1268 | 0.324 | -0.4130 | reduces_failure |
| `bm25_gap_1_10` | +1.0837 | 2.956 | -0.3414 | increases_failure |
| `dense_std` | -0.8327 | 0.435 | -0.3882 | reduces_failure |
| `bm25_ratio_1_5` | -0.4972 | 0.608 | -0.2110 | reduces_failure |
| `bm25_std` | -0.4515 | 0.637 | -0.3531 | reduces_failure |
| `bm25_gap_1_2` | +0.3808 | 1.464 | -0.2106 | increases_failure |
| `dense_gap_1_2` | +0.3767 | 1.457 | -0.2076 | increases_failure |
| `bm25_dense_jaccard_10` | -0.2730 | 0.761 | -0.3802 | reduces_failure |
| `n_chars` | -0.2610 | 0.770 | -0.2781 | reduces_failure |

## 6. Key Diagnostic Takeaways

1. **Retrieval & Ranking Misses Dominate Overall**: Across all 3,643 queries, `bm25_default` suffers far more total retrieval misses than `hybrid_zscore_bge`, primarily on vocabulary-mismatched FiQA questions. Combining BM25 + BGE-small cuts `retrieval_miss` sharply while keeping latency at 58 ms.
2. **Multi-Hop Partial Support is HotpotQA's Signature Failure**: On HotpotQA, retrieving 1 of 2 bridge paragraphs (`multihop_partial`) accounts for the majority of non-success retrieval cases — even strong single-hop rerankers miss the second hop when the bridge entity is absent from the question text.
3. **Distractor-Induced Reader Errors Outweigh Unfaithfulness**: On the 250-query HotpotQA QA sample, the extractive reader is highly faithful (SummaC-ZS NLI `> 0.96`), yet **distractor-induced errors** occur frequently even when gold context is in top-5, confirming Phase 7's +38% oracle-vs-retrieved F1 gap.
4. **Stage-1 Score Geometry Predicts Failure Before Generation**: Low top-1 dense/BM25 confidence, narrow top-1-to-top-10 score gaps, and low BM25/Dense top-10 Jaccard agreement are the strongest real-time predictors of failure — actionable signals for abstention or adaptive routing.

## 7. Representative Failure Cases (Licence-Compliant)

Text excerpts are shown below strictly for permissively licensed datasets (**HotpotQA CC BY-SA 4.0** and **Qasper CC BY 4.0**). Full structured examples (IDs, ranks, scores, and evidence flags for all 5 datasets) are stored in `results/failures/failure_examples.json`.

### `retrieval_miss` — `hotpotqa` / `bm25_default` (`5a8cefc155429941ae14df55`)
- **Query**: What is the english translation of the name of style of novel of which The Company is an example?
- **Diagnostics**: `best_gold_rank=None`, `gold_hits@10=0/2`, `nDCG@10=0.0000`
- **Predicted answer**: `Don Quixote de la Mancha` (F1=0.000, Faithfulness=0.974)

### `ranking_miss` — `hotpotqa` / `bm25_default` (`5ae601e45542992663a4f23b`)
- **Query**: Who served as a Prime Minister in postwar Britain?
- **Diagnostics**: `best_gold_rank=33`, `gold_hits@10=0/2`, `nDCG@10=0.0000`

### `chunk_boundary_split` — `qasper` / `bm25_default` (`1911.10742__cc8b4ed3985f9bfbe1b5d7761b31d9bd6a965444`)
- **Query**: How is intent annotated?
- **Diagnostics**: `best_gold_rank=2`, `gold_hits@10=1/1`, `nDCG@10=0.6309`

### `multihop_partial` — `hotpotqa` / `bm25_default` (`5a8b20b85542996c9b8d5fb5`)
- **Query**: Who was the  "King of Denmark, the Vends and the Goths, elected King of Norway's" brother?
- **Diagnostics**: `best_gold_rank=1`, `gold_hits@10=1/2`, `nDCG@10=0.6131`
- **Predicted answer**: `Christian Frederick` (F1=0.000, Faithfulness=0.967)

### `distractor_error` — `hotpotqa` / `bm25_default` (`5a760ab65542994ccc918697`)
- **Query**: Alfred Balk served as the secretary of the Committee on the Employment of Minority Groups in the News Media under which United States Vice President?
- **Diagnostics**: `best_gold_rank=1`, `gold_hits@10=2/2`, `nDCG@10=0.8175`
- **Predicted answer**: `Lyndon Johnson` (F1=0.000, Faithfulness=0.994)

### `unfaithful_generation` — `hotpotqa` / `bm25_default` (`5adbe1a7554299438c868cc3`)
- **Query**: What is the name of this Fortune 500 American company that operates a chain of retail home improvement stores that sponsored House Rules?
- **Diagnostics**: `best_gold_rank=1`, `gold_hits@10=2/2`, `nDCG@10=0.8066`
- **Predicted answer**: `Lowe's Companies, Inc.` (F1=0.500, Faithfulness=0.003)
