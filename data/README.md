# RAG Arena — Datasets, Official Sources & Licences

Raw datasets are stored in `data/raw/` (git-ignored) and never committed to this repository. Run `python scripts/download_data.py` to download and verify all five datasets automatically from their official upstream hosts.

## Dataset Registry & Licensing Policy

| Dataset | Domain | Official Source | Licence / Terms | Text in Committed Demo Pack (`/artifacts`)? |
|---|---|---|---|---|
| **BEIR SciFact** | Biomedical scientific claims | Official HF `BeIR/scifact` & `BeIR/scifact-qrels` (mirror of TU Darmstadt `scifact.zip`) | CC BY-NC 2.0 (Wadden et al., 2020); BEIR toolkit Apache-2.0 | **No** — IDs, ranks, scores & evidence flags only (local text hydrated from `data/raw/scifact/`) |
| **BEIR FiQA-2018** | Personal finance QA | Official HF `BeIR/fiqa` & `BeIR/fiqa-qrels` (mirror of TU Darmstadt `fiqa.zip`) | FiQA-2018 challenge / mixed StackExchange source terms | **No** — IDs, ranks, scores & evidence flags only (local text hydrated from `data/raw/fiqa/`) |
| **BEIR NFCorpus** | Nutrition / medical IR | Official HF `BeIR/nfcorpus` & `BeIR/nfcorpus-qrels` (mirror of TU Darmstadt `nfcorpus.zip`) | Academic research use only (NutritionFacts.org / PubMed, Boteva et al., 2016) | **No** — IDs, ranks, scores & evidence flags only (local text hydrated from `data/raw/nfcorpus/`) |
| **HotpotQA (Distractor)** | Multi-hop Wikipedia QA | Official HF `hotpotqa/hotpot_qa` (`distractor` parquet; project page `https://hotpotqa.github.io/`) | **CC BY-SA 4.0** (Yang et al., 2018) | **Yes** — sample snippets permitted with CC BY-SA 4.0 attribution |
| **Qasper v0.3** | Full-text NLP research papers | `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz` and `qasper-test-and-evaluator-v0.3.tgz` | **CC BY 4.0** (Dasigi et al., 2021) | **Yes** — sample snippets permitted with CC BY 4.0 attribution |

## Expected Folder Layout (`data/raw/`)

```text
data/raw/
  scifact/
    corpus.jsonl
    queries.jsonl
    qrels/
      train.tsv
      test.tsv
  fiqa/
    corpus.jsonl
    queries.jsonl
    qrels/
      train.tsv
      dev.tsv
      test.tsv
  nfcorpus/
    corpus.jsonl
    queries.jsonl
    qrels/
      train.tsv
      dev.tsv
      test.tsv
  hotpotqa/
    hotpot_train_v1.1.json
    hotpot_dev_distractor_v1.json
  qasper/
    qasper-train-v0.3.json
    qasper-dev-v0.3.json
    qasper-test-v0.3.json
```

## Citations

- **BEIR**: Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks Track.
- **SciFact**: Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., & Hajishirzi, H. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020.
- **FiQA-2018**: Maia, M., Handschuh, S., Freitas, A., Davis, B., McDermott, R., Zarrouk, M., & Balahur, A. (2018). *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering.* WWW '18 Companion.
- **NFCorpus**: Boteva, V., Gholipour, D., Sokolov, A., & Riezler, S. (2016). *A Full-Text Learning to Rank Dataset for Medical Information Retrieval.* ECIR 2016.
- **HotpotQA**: Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* EMNLP 2018.
- **Qasper**: Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., & Gardner, M. (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers.* NAACL-HLT 2021.
