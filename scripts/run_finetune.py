"""Phase 6: Fine-tune bi-encoder (all-MiniLM-L6-v2) and cross-encoder (ms-marco-MiniLM-L6) on FiQA.

Protocol:
  1. Mine leakage-free dense hard negatives (ranks 6..50 + random neg) on FiQA train only
     + verify with assert_zero_leakage().
  2. Tune learning rate on FiQA dev only (3 LR values per component).
  3. Train 3 independent seeds (42, 1337, 2025) with locked dev hyperparameters.
  4. Evaluate off-the-shelf vs fine-tuned BOTH in-domain (FiQA test) and cross-domain
     (SciFact, NFCorpus, HotpotQA test) to measure domain adaptation vs forgetting.
  5. Save seed-42 fine-tuned runs under data/processed/runs/ for Phases 8-11.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.data.loaders import load_dataset
from ragarena.evaluation import bootstrap_ci, compare_systems, evaluate_run
from ragarena.finetune.bi_encoder import finetune_bi_encoder, make_finetuned_retriever
from ragarena.finetune.cross_encoder import finetune_cross_encoder
from ragarena.finetune.mining import assert_zero_leakage, build_dense_hard_negatives
from ragarena.fusion.fusion import weighted_score_fusion
from ragarena.rerank.cross_encoder import CrossEncoderReranker
from ragarena.retrieval.dense import DEFAULT_DENSE_MODELS
from ragarena.utils.config import load_config, save_config
from ragarena.utils.logging import get_logger, mlflow_run
from ragarena.utils.seed import set_global_seed

logger = get_logger("ragarena.finetune")

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
CKPT_ROOT = Path("data/processed/checkpoints")
RUNS_DIR = Path("data/processed/runs")


def _load_run(dataset: str, split: str, pipeline: str) -> dict[str, dict[str, float]]:
    return json.loads((RUNS_DIR / dataset / split / f"{pipeline}.json").read_text(encoding="utf-8"))


def _save_run(dataset: str, split: str, pipeline: str, run: dict[str, dict[str, float]]) -> None:
    p = RUNS_DIR / dataset / split / f"{pipeline}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(run), encoding="utf-8")


def _plot_finetune_comparison(summary_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    datasets = ["fiqa", "scifact", "nfcorpus", "hotpotqa"]
    labels = ["FiQA\n(In-Domain)", "SciFact\n(Cross)", "NFCorpus\n(Cross)", "HotpotQA\n(Cross)"]

    for ax, (model_grp, base_label, ft_label, title) in zip(
        axes,
        [
            ("bi_encoder", "Off-the-shelf MiniLM-L6", "Fine-tuned MiniLM-L6 (3-seed)", "Bi-Encoder: In-Domain Gain vs. Cross-Domain Transfer"),
            ("cross_encoder", "Off-the-shelf MS-MARCO CE", "Listwise Fine-tuned CE (3-seed)", "Cross-Encoder Reranker (on Hybrid): In- vs. Cross-Domain"),
        ],
        strict=True,
    ):
        sub = summary_df[summary_df["component"] == model_grp]
        base_vals = [float(sub[(sub["dataset"] == d) & (sub["variant"] == "off_the_shelf")]["ndcg@10"].iloc[0]) for d in datasets]
        ft_vals = [float(sub[(sub["dataset"] == d) & (sub["variant"] == "finetuned_mean")]["ndcg@10"].iloc[0]) for d in datasets]
        ft_stds = [float(sub[(sub["dataset"] == d) & (sub["variant"] == "finetuned_mean")]["seed_std"].iloc[0]) for d in datasets]

        x = np.arange(len(datasets))
        w = 0.35
        ax.bar(x - w / 2, base_vals, width=w, label=base_label, color="#64748b", alpha=0.8)
        ax.bar(x + w / 2, ft_vals, width=w, yerr=ft_stds, capsize=4, label=ft_label, color="#ec4899", alpha=0.88)
        for xi, (bv, fv) in enumerate(zip(base_vals, ft_vals, strict=True)):
            delta = fv - bv
            sign = "+" if delta >= 0 else ""
            ax.text(xi + w / 2, fv + ft_stds[xi] + 0.015, f"{sign}{delta:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Test nDCG@10")
        ax.set_ylim(0, min(1.0, max(max(base_vals), max(ft_vals)) + 0.13))
        ax.set_title(title)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "finetune_in_vs_cross_domain.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/finetune.yaml", base_path="configs/base.yaml")
    set_global_seed(42)
    save_config(cfg, RESULTS_DIR / "finetune_config.yaml")

    base_bi_key = str(cfg["bi_encoder"]["base_key"])
    base_bi_spec = DEFAULT_DENSE_MODELS[base_bi_key]
    miner_spec = DEFAULT_DENSE_MODELS[str(cfg["mining"]["miner_model_key"])]
    base_ce_name = str(cfg["cross_encoder"]["base_model"])
    seeds = [int(s) for s in cfg["seeds"]]
    rerank_depth = int(cfg["cross_encoder"]["rerank_depth"])

    logger.info("Loading FiQA and mining leakage-free dense hard negatives on train split...")
    fiqa = load_dataset("fiqa")
    triplets, groups = build_dense_hard_negatives(
        fiqa,
        miner_spec,
        max_queries=int(cfg["mining"]["max_queries"]),
        n_hard=int(cfg["mining"]["n_hard"]),
        n_random=int(cfg["mining"]["n_random"]),
        skip_top_n=int(cfg["mining"]["skip_top_n"]),
        seed=42,
    )
    assert_zero_leakage(triplets, fiqa, groups=groups)
    logger.info("Mined %d leakage-verified triplets & %d listwise groups from FiQA train.", len(triplets), len(groups))

    fiqa_corpus = {did: d.full_text for did, d in fiqa.corpus.items()}
    fiqa_dev_q = {qid: q.text for qid, q in fiqa.queries["dev"].items()}
    fiqa_dev_qrels = fiqa.qrels["dev"]

    eval_ds_names = ["fiqa", "scifact", "nfcorpus", "hotpotqa"]
    bundles = {"fiqa": fiqa}
    for ds in ("scifact", "nfcorpus", "hotpotqa"):
        bundles[ds] = load_dataset(ds)

    # 1. Bi-encoder LR sweep on FiQA dev
    logger.info("=== Tuning Bi-Encoder (%s) LR on FiQA Dev ===", base_bi_spec.model_name)
    best_bi_lr = float(cfg["bi_encoder"]["dev_lr_grid"][0])
    best_bi_dev = -1.0
    bi_dev_sweep: list[dict[str, Any]] = []
    for lr in cfg["bi_encoder"]["dev_lr_grid"]:
        lr_f = float(lr)
        ckpt, tr_s = finetune_bi_encoder(
            base_bi_spec,
            triplets,
            CKPT_ROOT / f"dev_sweep_minilm_lr{lr_f}",
            lr=lr_f,
            epochs=1,
            batch_size=int(cfg["bi_encoder"]["batch_size"]),
            seed=42,
        )
        ret = make_finetuned_retriever(ckpt, base_bi_spec, key=f"bi_dev_{lr_f}", batch_size=256)
        ret.fit(fiqa_corpus, cache_tag=None)
        dev_run, _ = ret.search_batch(fiqa_dev_q, top_k=100, measure_single_query_latency=False)
        dev_macro, _ = evaluate_run(fiqa_dev_qrels, dev_run, ks=(10,))
        ret.release_gpu()
        bi_dev_sweep.append({"lr": lr_f, "dev_ndcg@10": round(dev_macro["ndcg@10"], 5), "train_s": round(tr_s, 1)})
        logger.info("  Bi-Encoder dev lr=%.1e -> dev nDCG@10=%.4f (%.1fs)", lr_f, dev_macro["ndcg@10"], tr_s)
        if dev_macro["ndcg@10"] > best_bi_dev:
            best_bi_dev = dev_macro["ndcg@10"]
            best_bi_lr = lr_f

    # 2. Cross-encoder listwise LR sweep on FiQA dev
    logger.info("=== Tuning Listwise Cross-Encoder LR on FiQA Dev ===")
    fiqa_dev_first = _load_run("fiqa", "dev", "hybrid_zscore_bge")
    best_ce_lr = float(cfg["cross_encoder"]["dev_lr_grid"][0])
    best_ce_dev = -1.0
    ce_dev_sweep: list[dict[str, Any]] = []
    for lr in cfg["cross_encoder"]["dev_lr_grid"]:
        lr_f = float(lr)
        ckpt, tr_s = finetune_cross_encoder(
            base_ce_name,
            groups,
            CKPT_ROOT / f"dev_sweep_ce_listwise_lr{lr_f}",
            lr=lr_f,
            epochs=1,
            groups_per_batch=int(cfg["cross_encoder"]["groups_per_batch"]),
            seed=42,
        )
        rr = CrossEncoderReranker(str(ckpt), batch_size=128)
        dev_rr, _ = rr.rerank_run(
            fiqa_dev_q, fiqa_corpus, fiqa_dev_first, rerank_depth=rerank_depth, top_k=100, measure_latency=False
        )
        dev_macro, _ = evaluate_run(fiqa_dev_qrels, dev_rr, ks=(10,))
        rr.release_gpu()
        ce_dev_sweep.append({"lr": lr_f, "dev_ndcg@10": round(dev_macro["ndcg@10"], 5), "train_s": round(tr_s, 1)})
        logger.info("  Cross-Encoder dev lr=%.1e -> dev nDCG@10=%.4f (%.1fs)", lr_f, dev_macro["ndcg@10"], tr_s)
        if dev_macro["ndcg@10"] > best_ce_dev:
            best_ce_dev = dev_macro["ndcg@10"]
            best_ce_lr = lr_f

    # 3. Record off-the-shelf baselines
    per_seed_rows: list[dict[str, Any]] = []
    ots_per_q: dict[tuple[str, str], dict[str, float]] = {}
    ots_ce = CrossEncoderReranker(base_ce_name, batch_size=128)
    for ds in eval_ds_names:
        b = bundles[ds]
        c_map = {did: d.full_text for did, d in b.corpus.items()}
        t_q = {qid: q.text for qid, q in b.queries["test"].items()}
        t_qr = b.qrels["test"]

        bi_run = _load_run(ds, "test", base_bi_key)
        bi_m, bi_pq = evaluate_run(t_qr, bi_run, ks=(10, 100))
        bi_ci = bootstrap_ci(list(bi_pq["ndcg@10"].values()), seed=42)
        ots_per_q[("bi_encoder", ds)] = bi_pq["ndcg@10"]
        per_seed_rows.append(
            {
                "component": "bi_encoder",
                "variant": "off_the_shelf",
                "seed": 0,
                "dataset": ds,
                "regime": "in_domain" if ds == "fiqa" else "cross_domain",
                "ndcg@10": round(bi_m["ndcg@10"], 5),
                "ndcg@10_ci_low": round(bi_ci.ci_low, 5),
                "ndcg@10_ci_high": round(bi_ci.ci_high, 5),
                "recall@10": round(bi_m["recall@10"], 5),
                "recall@100": round(bi_m["recall@100"], 5),
                "mrr@10": round(bi_m["mrr@10"], 5),
            }
        )

        hz_run = _load_run(ds, "test", "hybrid_zscore_bge")
        ce_run, _ = ots_ce.rerank_run(t_q, c_map, hz_run, rerank_depth=rerank_depth, top_k=100, measure_latency=False)
        ce_m, ce_pq = evaluate_run(t_qr, ce_run, ks=(10, 100))
        ce_ci = bootstrap_ci(list(ce_pq["ndcg@10"].values()), seed=42)
        ots_per_q[("cross_encoder", ds)] = ce_pq["ndcg@10"]
        per_seed_rows.append(
            {
                "component": "cross_encoder",
                "variant": "off_the_shelf",
                "seed": 0,
                "dataset": ds,
                "regime": "in_domain" if ds == "fiqa" else "cross_domain",
                "ndcg@10": round(ce_m["ndcg@10"], 5),
                "ndcg@10_ci_low": round(ce_ci.ci_low, 5),
                "ndcg@10_ci_high": round(ce_ci.ci_high, 5),
                "recall@10": round(ce_m["recall@10"], 5),
                "recall@100": round(ce_m["recall@100"], 5),
                "mrr@10": round(ce_m["mrr@10"], 5),
            }
        )
    ots_ce.release_gpu()

    # 4. Train 3 seeds & evaluate in-domain + cross-domain
    bi_epochs = int(cfg["bi_encoder"]["epochs"])
    ce_epochs = int(cfg["cross_encoder"]["epochs"])
    sig_results: list[dict[str, Any]] = []

    for seed in seeds:
        logger.info("=== 3-Seed Fine-Tuning: seed=%d ===", seed)
        bi_ckpt, bi_s = finetune_bi_encoder(
            base_bi_spec,
            triplets,
            CKPT_ROOT / f"minilm_fiqa_s{seed}",
            lr=best_bi_lr,
            epochs=bi_epochs,
            batch_size=int(cfg["bi_encoder"]["batch_size"]),
            seed=seed,
        )
        ret = make_finetuned_retriever(bi_ckpt, base_bi_spec, key=f"minilm_ft_s{seed}", batch_size=256)
        for ds in eval_ds_names:
            b = bundles[ds]
            c_map = {did: d.full_text for did, d in b.corpus.items()}
            t_q = {qid: q.text for qid, q in b.queries["test"].items()}
            t_qr = b.qrels["test"]
            ret.fit(c_map, cache_tag=None)
            run, _ = ret.search_batch(t_q, top_k=100, measure_single_query_latency=False)
            m, pq = evaluate_run(t_qr, run, ks=(10, 100))
            ci = bootstrap_ci(list(pq["ndcg@10"].values()), seed=42)
            per_seed_rows.append(
                {
                    "component": "bi_encoder",
                    "variant": "finetuned",
                    "seed": seed,
                    "dataset": ds,
                    "regime": "in_domain" if ds == "fiqa" else "cross_domain",
                    "ndcg@10": round(m["ndcg@10"], 5),
                    "ndcg@10_ci_low": round(ci.ci_low, 5),
                    "ndcg@10_ci_high": round(ci.ci_high, 5),
                    "recall@10": round(m["recall@10"], 5),
                    "recall@100": round(m["recall@100"], 5),
                    "mrr@10": round(m["mrr@10"], 5),
                    "train_s": round(bi_s, 1),
                }
            )
            if seed == 42:
                _save_run(ds, "test", "finetuned_minilm", run)
                bm25_t = _load_run(ds, "test", "bm25_default")
                hyb_ft, _ = weighted_score_fusion(bm25_t, run, alpha=0.25 if ds == "fiqa" else 0.4, norm="zscore", top_k=100)
                _save_run(ds, "test", "finetuned_hybrid_minilm", hyb_ft)
                cmp = compare_systems(ots_per_q[("bi_encoder", ds)], pq["ndcg@10"])
                sig_results.append({"component": "bi_encoder", "dataset": ds, "seed": 42, **cmp})
            logger.info("  [Bi-FT s=%d] %-10s nDCG@10=%.4f (R@10=%.4f)", seed, ds, m["ndcg@10"], m["recall@10"])
        ret.release_gpu()

        ce_ckpt, ce_s = finetune_cross_encoder(
            base_ce_name,
            groups,
            CKPT_ROOT / f"ce_listwise_fiqa_s{seed}",
            lr=best_ce_lr,
            epochs=ce_epochs,
            groups_per_batch=int(cfg["cross_encoder"]["groups_per_batch"]),
            seed=seed,
        )
        rr = CrossEncoderReranker(str(ce_ckpt), batch_size=128)
        for ds in eval_ds_names:
            b = bundles[ds]
            c_map = {did: d.full_text for did, d in b.corpus.items()}
            t_q = {qid: q.text for qid, q in b.queries["test"].items()}
            t_qr = b.qrels["test"]
            hz_run = _load_run(ds, "test", "hybrid_zscore_bge")
            run, _ = rr.rerank_run(t_q, c_map, hz_run, rerank_depth=rerank_depth, top_k=100, measure_latency=False)
            m, pq = evaluate_run(t_qr, run, ks=(10, 100))
            ci = bootstrap_ci(list(pq["ndcg@10"].values()), seed=42)
            per_seed_rows.append(
                {
                    "component": "cross_encoder",
                    "variant": "finetuned",
                    "seed": seed,
                    "dataset": ds,
                    "regime": "in_domain" if ds == "fiqa" else "cross_domain",
                    "ndcg@10": round(m["ndcg@10"], 5),
                    "ndcg@10_ci_low": round(ci.ci_low, 5),
                    "ndcg@10_ci_high": round(ci.ci_high, 5),
                    "recall@10": round(m["recall@10"], 5),
                    "recall@100": round(m["recall@100"], 5),
                    "mrr@10": round(m["mrr@10"], 5),
                    "train_s": round(ce_s, 1),
                }
            )
            if seed == 42:
                _save_run(ds, "test", "finetuned_hybrid_ce", run)
                cmp = compare_systems(ots_per_q[("cross_encoder", ds)], pq["ndcg@10"])
                sig_results.append({"component": "cross_encoder", "dataset": ds, "seed": 42, **cmp})
            logger.info("  [CE-FT s=%d] %-10s nDCG@10=%.4f (R@10=%.4f)", seed, ds, m["ndcg@10"], m["recall@10"])
        rr.release_gpu()

    raw_df = pd.DataFrame(per_seed_rows)
    summary_rows: list[dict[str, Any]] = []
    for comp in ("bi_encoder", "cross_encoder"):
        for ds in eval_ds_names:
            ots = raw_df[(raw_df["component"] == comp) & (raw_df["dataset"] == ds) & (raw_df["variant"] == "off_the_shelf")].iloc[0]
            fts = raw_df[(raw_df["component"] == comp) & (raw_df["dataset"] == ds) & (raw_df["variant"] == "finetuned")]
            summary_rows.append(
                {
                    "component": comp,
                    "variant": "off_the_shelf",
                    "dataset": ds,
                    "regime": ots["regime"],
                    "ndcg@10": float(ots["ndcg@10"]),
                    "seed_std": 0.0,
                    "ndcg@10_ci_low": float(ots["ndcg@10_ci_low"]),
                    "ndcg@10_ci_high": float(ots["ndcg@10_ci_high"]),
                    "recall@10": float(ots["recall@10"]),
                    "mrr@10": float(ots["mrr@10"]),
                }
            )
            summary_rows.append(
                {
                    "component": comp,
                    "variant": "finetuned_mean",
                    "dataset": ds,
                    "regime": ots["regime"],
                    "ndcg@10": round(float(fts["ndcg@10"].mean()), 5),
                    "seed_std": round(float(fts["ndcg@10"].std(ddof=1)), 5),
                    "ndcg@10_ci_low": round(float(fts["ndcg@10_ci_low"].mean()), 5),
                    "ndcg@10_ci_high": round(float(fts["ndcg@10_ci_high"].mean()), 5),
                    "recall@10": round(float(fts["recall@10"].mean()), 5),
                    "mrr@10": round(float(fts["mrr@10"].mean()), 5),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    raw_df.to_csv(RESULTS_DIR / "finetune_per_seed.csv", index=False)
    summary_df.to_csv(RESULTS_DIR / "finetune.csv", index=False)

    (RESULTS_DIR / "finetune_detailed.json").write_text(
        json.dumps(
            {
                "n_train_triplets": len(triplets),
                "n_train_groups": len(groups),
                "bi_base_model": base_bi_spec.model_name,
                "ce_base_model": base_ce_name,
                "best_bi_lr": best_bi_lr,
                "best_ce_lr": best_ce_lr,
                "bi_dev_sweep": bi_dev_sweep,
                "ce_dev_sweep": ce_dev_sweep,
                "summary": summary_rows,
                "per_seed": per_seed_rows,
                "significance_tests_seed42": sig_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _plot_finetune_comparison(summary_df)
    with mlflow_run("ragarena", "phase6_finetune_dense_neg", params={"bi_lr": best_bi_lr, "ce_lr": best_ce_lr}) as mlf:
        if mlf is not None:
            for r in summary_rows:
                if r["variant"] == "finetuned_mean":
                    mlf.log_metric(f"ft_{r['component']}_{r['dataset']}_ndcg10", float(r["ndcg@10"]))

    print("\n=== PHASE 6 FINE-TUNING SUMMARY (DENSE-MINED NEGATIVES + LISTWISE CE) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
