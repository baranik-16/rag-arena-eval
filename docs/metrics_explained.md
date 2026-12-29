# Metrics Explained — Plain-Language Guide

RAG Arena implements every retrieval, RAG, and statistical metric from scratch in [`src/ragarena/evaluation/`](../src/ragarena/evaluation/) and verifies retrieval metric parity against `ranx` to within `1e-6`.

---

## 1. Retrieval Metrics (Did we find the right passages?)

Suppose a query has 2 gold relevant documents (`D2` with grade 2, `D5` with grade 1), and a retriever returns `[D1, D2, D3, D5, D4]`.

```text
Rank:   1      2        3      4        5
Doc:  [ D1 ] [ D2 ★ ] [ D3 ] [ D5 ★ ] [ D4 ]
Rel:    0      2        0      1        0
```

| Metric | Plain-English Meaning | Value on Example (`k=5`) |
|---|---|---|
| **Recall@k** | What fraction of all relevant docs appeared anywhere in the top $k$? | $2 / 2 = 1.000$ |
| **Success@k (HitRate@k)** | Did we find *at least one* relevant doc in the top $k$? | $1.000$ |
| **Full-Support Recall@k** | Did we find *every* gold doc in the top $k$? Crucial for 2-hop HotpotQA where finding 1 of 2 paragraphs still breaks the reasoning chain. | $1.000$ (at $k=3$ it is $0.000$!) |
| **MRR@10** | How early did the *first* relevant doc appear? Equals $1 / \text{first rank}$. | $1 / 2 = 0.500$ |
| **MAP (Average Precision)** | Average of `Precision@i` measured at every rank $i$ where a relevant doc appears, divided by total relevant docs. | $\frac{1/2 + 2/4}{2} = 0.500$ |
| **nDCG@10** | Graded, position-discounted quality score comparing your ranking's gain against the ideal ranking. Uses Burges exponential gain $(2^{\text{rel}}-1)/\log_2(i+1)$ (matching BEIR & `trec_eval`). | $\text{DCG} = \frac{3}{\log_2 3} + \frac{1}{\log_2 5} \approx 2.323$; $\text{IDCG} = \frac{3}{\log_2 2} + \frac{1}{\log_2 3} \approx 3.631$; $\text{nDCG@5} \approx 0.640$ |

```mermaid
flowchart LR
  Q["Query + Corpus"] --> R["Retriever Top-k"]
  R --> REC["Recall@k & Full-Support Recall@k\n(Coverage)"]
  R --> RNK["nDCG@10, MRR@10, MAP\n(Ranking Order)"]
  R --> CTX["Top-5 Context Window"]
  CTX --> GEN["Reader Answer"]
  GEN --> F1["EM / Token-F1\n(Answer Correctness)"]
  GEN --> FAITH["Validated Judge\n(Faithfulness / Groundedness)"]
```

---

## 2. RAG Metrics (Did the retrieved context produce a faithful, correct answer?)

- **Context Precision@k**: Measures whether relevant chunks appear at the *top* of the context window passed to the reader (not buried after distractors). Equal to precision averaged across hit positions within top-$k$.
- **Context Recall@k**: Fraction of gold evidence documents contained inside the top-$k$ context window.
- **Exact Match (EM) & Token-F1**: Standard SQuAD / HotpotQA answer comparison after lowercasing, removing punctuation, stripping English articles (`a`, `an`, `the`), and collapsing whitespace.
- **Faithfulness (Groundedness)**: Fraction of atomic claims in the generated answer that are entailed/supported by the retrieved context passages — evaluated only with judges validated on our perturbation benchmark (Phase 7).
- **Citation Precision / Recall / F1**: When a reader cites passage IDs, how accurately its citations match gold evidence passages.

---

## 3. Statistical Rigor (Is a +0.02 gain real or noise?)

Single point estimates can mislead on 300-query benchmarks like SciFact or NFCorpus. Every headline comparison reports:

1. **95% Bootstrap Confidence Intervals**: Resample queries with replacement 2,000 times (fixed seed `42`) and take the 2.5th and 97.5th percentiles of the macro mean.
2. **Paired Significance Tests**: Because two pipelines are evaluated on the *exact same* queries, we compare per-query deltas $\Delta_q = m_B(q) - m_A(q)$ using both a **centered paired bootstrap test** and a **Wilcoxon signed-rank test**.
3. **Holm-Bonferroni Correction**: When comparing multiple pipelines against a baseline, raw p-values are adjusted step-down to control the family-wise error rate ($\alpha = 0.05$).
4. **Effect Sizes & Win/Tie/Loss**: Paired Cohen's $d_z$, non-parametric Cliff's $\delta$, and exact counts of queries where pipeline B wins, ties, or loses against A.
