# RAG Arena — Design & Experimental Decisions Log

All methodological choices, split policies, compute budgets, and selection criteria are pre-registered here **before** running test evaluations to avoid post-hoc bias.

---

## 1. Environment & Tooling
- **OS / Shell**: Windows (PowerShell 5.1).
- **Python**: Python `3.12.10` (system default; compatible with all pinned libraries and CUDA PyTorch). Virtual environment located in `.venv/`.
- **Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, CUDA 12.9 driver). All latency benchmarks will report hardware, batch size, and CPU vs GPU execution mode explicitly.
- **Reproducibility**: Unified seed utility `set_global_seed(42)` across Python, NumPy, and PyTorch.

---

## 2. Dataset Split Policy (Zero Test Leakage)
1. **BEIR (SciFact, FiQA-2018, NFCorpus)**:
   - Official `test` qrels are strictly held out for final reporting only.
   - Official `train` qrels are used for fine-tuning and router training.
   - Where an official `dev` split exists (FiQA, NFCorpus), `dev` is used for Optuna hyperparameter tuning and model selection.
   - Where no official `dev` split exists (SciFact), a deterministic 15% stratified dev split is carved from `train` with seed `42`; the remaining 85% of `train` is used for fine-tuning.
2. **HotpotQA (Distractor setting)**:
   - Official `hotpot_train_v1.1.json` (sampled subset, fixed seed `42`) is used exclusively for fine-tuning and router training.
   - Official `hotpot_dev_distractor_v1.json` is split 50/50 (fixed seed `42`, stratified by question type `bridge` vs `comparison`) into a tuning `dev` half and a held-out `test` half.
   - Paragraph-level corpus is built from the unique union of context paragraphs of the sampled questions; gold evidence = supporting-fact paragraphs.
3. **Qasper (v0.3 full-text NLP papers)**:
   - Official `train`, `dev`, and `test` splits are preserved at the paper level (zero paper overlap across splits).
4. **Automated Guard**: `tests/test_leakage.py` asserts disjoint query IDs across splits and confirms no test query or test-only gold passage leaks into fine-tuning sets.

---

## 3. Pre-Registered Pipeline Selection Rule
Evaluated on the held-out `test` splits across all 5 datasets **after** all hyperparameters are locked on `dev`:

1. **Best Overall Pipeline (Latency-Constrained)**: Highest macro-averaged `nDCG@10` across all 5 datasets subject to mean per-dataset p95 retrieval latency ≤ **150 ms/query** on the benchmark machine.
2. **Best Quality Pipeline (Unconstrained)**: Highest macro-averaged `nDCG@10` across all 5 datasets regardless of latency.
3. **Best Cheap / Fast Pipeline**: Highest macro-averaged `nDCG@10` among pipelines with p95 retrieval latency ≤ **20 ms/query** and minimal compute footprint (no cross-encoder or LLM at query time).
4. **Best End-to-End RAG Pipeline**: Highest harmonic mean of `Token-F1` and validated-judge `Faithfulness` across the fixed HotpotQA + Qasper generation evaluation sample.

---

## 4. Statistical Rigor
- **Confidence Intervals**: 2,000-resample paired/non-parametric bootstrap 95% CIs over queries.
- **Significance Testing**: Paired bootstrap test + Wilcoxon signed-rank test with **Holm-Bonferroni** correction across pairwise comparisons ($\alpha = 0.05$).
- **Multi-seed Fine-Tuning**: Minimum 3 random seeds (`42`, `1337`, `2025`) for fine-tuned bi-encoder and cross-encoder runs.

---

## 5. LLM & Generation Caps
- All retrieval experiments (Phases 3–6, 8–10) run 100% offline without any LLM API calls.
- Optional Gemini API calls (Phase 4 query expansion / HyDE and Phase 7 generative reader / LLM judge) are disk-cached by SHA-256 of `(model, system_instruction, prompt, temperature, max_output_tokens)`, rate-limited, and capped at **1,500 live calls per experiment** (fixed sample of up to 300 evaluation questions across top 5 pipelines).
- A fully local offline pipeline (extractive QA reader + NLI cross-encoder faithfulness judge) is always evaluated so every claim is reproducible offline.

---

## 6. Licensing & Demo Pack Policy
- Raw datasets (`data/raw/`) and processed indexes (`data/processed/`) are git-ignored and never committed.
- `artifacts/` (committed demo pack, kept strictly < 50 MB) stores passage text **only** for datasets whose verified licence permits redistribution with attribution. For any dataset with restrictive or unclear redistribution terms, `artifacts/` stores document IDs, ranks, scores, and evidence flags only, and text is hydrated locally when `data/raw/` is present.

---

## 7. UI v2 Redesign Decisions (Branch `ui-v2`)
- **Visual System**: Laboratory-instrument / schematic layout with warm drafting paper (`dimmer=0`) and deep slate (`dimmer=1`), solid 1px hairline rules, flat fills, figure numbers (`Fig. N`), and margin sidenotes. All 17 retired v1 decorative/motion patterns are removed from the bundle.
- **Typography & Icons**: SIL OFL fonts (`Bricolage Grotesque`, `Public Sans`, `IBM Plex Mono`, variable `Roboto Flex` for uncertainty numerals via `wght`/`wdth` axes) and `@phosphor-icons/react` (replacing `lucide-react` and `framer-motion` animations).
- **Theme Dimmer Contrast Clamping**: Continuous `dimmer` value in `[0, 1]` interpolates surface lightness while clamping the mid-band (`0.38–0.62`) so ink flips polarity across a contrast-safe step, preserving WCAG AA (`>= 4.5:1` text, `>= 3:1` UI elements) at every slider position.
- **Honest Estimation Rule**: `<Scrub />` snaps to evaluated grid points by default; any interpolated surface between evaluated dots in the Quality Landscape (`d3-contour`) renders with dashed strokes and an explicit `"estimated"` label.
- **Destructive Confirmation**: Clearing the Investigation Board replaces hold-to-confirm with an immediate clear paired with a 6-second **Undo toast** countdown restoring the full board snapshot.
- **Additional Precomputed Artefacts**: `artifacts/{story,landscape,constellation,latency_breakdown}.json` generated directly from `results/` and cached runs in `data/processed/runs/` by `scripts/export_ui_v2_artifacts.py`, verified by automated parity tests against `results/` and served via `/story`, `/landscape`, `/constellation`, `/rank-flow/{dataset}/{query_id}`, and `/latency/{dataset}/{query_id}` without breaking any existing v1 endpoint.
