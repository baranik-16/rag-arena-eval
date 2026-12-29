"""Audit all 5 real datasets and generate summary tables, JSON stats, and figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragarena.data.loaders import load_dataset
from ragarena.utils.logging import get_logger

logger = get_logger("ragarena.audit")

DATASETS = ["scifact", "fiqa", "nfcorpus", "hotpotqa", "qasper"]
OUT_DIR = Path("results/audit")


def _approx_tokens(text: str) -> int:
    return len(text.split())


def audit_bundle(name: str) -> tuple[dict[str, Any], list[int], list[float]]:
    bundle = load_dataset(name)
    doc_lengths = [_approx_tokens(doc.full_text) for doc in bundle.corpus.values()]
    arr = np.array(doc_lengths, dtype=np.float64)

    # Duplicate document check (normalized whitespace/lowercase hash)
    seen_hashes: set[str] = set()
    dup_docs = 0
    for doc in bundle.corpus.values():
        norm = " ".join(doc.full_text.lower().split())
        h = hashlib.md5(norm.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            dup_docs += 1
        else:
            seen_hashes.add(h)

    split_stats: dict[str, Any] = {}
    split_query_texts: dict[str, set[str]] = {}
    for split in ("train", "dev", "test"):
        q_dict = bundle.queries.get(split, {})
        qr_dict = bundle.qrels.get(split, {})
        rel_counts = [len(rels) for rels in qr_dict.values()]
        multi_rel = sum(1 for c in rel_counts if c > 1)
        q_lens = [_approx_tokens(q.text) for q in q_dict.values()]
        split_query_texts[split] = {" ".join(q.text.lower().split()) for q in q_dict.values()}
        split_stats[split] = {
            "n_queries": len(q_dict),
            "n_qrels": int(sum(rel_counts)),
            "avg_rel_per_query": round(float(np.mean(rel_counts)), 3) if rel_counts else 0.0,
            "frac_multi_relevant": round(multi_rel / len(rel_counts), 4) if rel_counts else 0.0,
            "avg_query_tokens": round(float(np.mean(q_lens)), 2) if q_lens else 0.0,
        }

    # Check exact query text overlap across splits
    overlap_train_test = len(split_query_texts["train"] & split_query_texts["test"])
    overlap_dev_test = len(split_query_texts["dev"] & split_query_texts["test"])
    overlap_train_dev = len(split_query_texts["train"] & split_query_texts["dev"])

    # Evidence positions for Qasper
    ev_positions: list[float] = []
    n_queries_with_spans = 0
    if name == "qasper":
        for split in ("train", "dev", "test"):
            for q in bundle.queries[split].values():
                if q.evidence_spans:
                    n_queries_with_spans += 1
                    for sp in q.evidence_spans:
                        ev_positions.append(float(sp["rel_pos"]))

    summary: dict[str, Any] = {
        "dataset": name,
        "display_name": bundle.licence_info["display_name"],
        "domain": bundle.licence_info["domain"],
        "licence": bundle.licence_info["licence"],
        "allow_text_redistribution": bundle.allow_text_redistribution,
        "n_docs": len(bundle.corpus),
        "duplicate_docs": dup_docs,
        "doc_tokens_mean": round(float(arr.mean()), 1),
        "doc_tokens_median": round(float(np.median(arr)), 1),
        "doc_tokens_p95": round(float(np.percentile(arr, 95)), 1),
        "doc_tokens_max": int(arr.max()),
        "splits": split_stats,
        "query_text_overlap": {
            "train_test": overlap_train_test,
            "dev_test": overlap_dev_test,
            "train_dev": overlap_train_dev,
        },
        "notes": bundle.notes,
    }
    if name == "qasper":
        summary["qasper_evidence_stats"] = {
            "queries_with_matched_spans": n_queries_with_spans,
            "total_matched_spans": len(ev_positions),
            "mean_rel_position": round(float(np.mean(ev_positions)), 4) if ev_positions else None,
            "median_rel_position": round(float(np.median(ev_positions)), 4) if ev_positions else None,
        }

    return summary, doc_lengths, ev_positions


def plot_audit_figures(
    summaries: list[dict[str, Any]],
    lengths_by_ds: dict[str, list[int]],
    qasper_positions: list[float],
) -> None:
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Document length distributions (log scale)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    palette = ["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444"]
    data = [np.log10(np.maximum(1, lengths_by_ds[ds])) for ds in DATASETS]
    bp = ax.boxplot(
        data,
        tick_labels=[s["display_name"] for s in summaries],
        patch_artist=True,
        showfliers=False,
    )
    for patch, col in zip(bp["boxes"], palette, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.set_ylabel("Document length (log10 whitespace tokens)")
    ax.set_title("Corpus Document Length Distributions Across All 5 Benchmarks")
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["10", "100", "1,000", "10,000"])
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "doc_lengths.png")
    plt.close(fig)

    # 2. Qasper evidence relative position distribution
    if qasper_positions:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(qasper_positions, bins=25, color="#ef4444", alpha=0.75, edgecolor="white")
        ax.axvline(float(np.median(qasper_positions)), color="#111827", linestyle="--", label="Median")
        ax.set_xlabel("Relative position inside full-text paper (0 = start, 1 = end)")
        ax.set_ylabel("Matched gold evidence spans")
        ax.set_title("Qasper: Where Gold Evidence Appears Inside Full-Text Papers")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "qasper_evidence_positions.png")
        plt.close(fig)

    # 3. Dataset scale overview (docs & test queries)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    names = [s["display_name"] for s in summaries]
    docs = [s["n_docs"] for s in summaries]
    test_qs = [s["splits"]["test"]["n_queries"] for s in summaries]
    ax1.barh(names, docs, color=palette, alpha=0.8)
    ax1.set_xscale("log")
    ax1.set_xlabel("Corpus documents (log scale)")
    ax1.set_title("Corpus Size")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(names, test_qs, color=palette, alpha=0.8)
    ax2.set_xlabel("Held-out test queries")
    ax2.set_title("Test Evaluation Queries")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dataset_overview.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    lengths_by_ds: dict[str, list[int]] = {}
    qasper_positions: list[float] = []

    for ds in DATASETS:
        logger.info("Auditing dataset: %s", ds)
        s, lengths, ev_pos = audit_bundle(ds)
        summaries.append(s)
        lengths_by_ds[ds] = lengths
        if ds == "qasper":
            qasper_positions = ev_pos

    (OUT_DIR / "audit_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    rows = []
    for s in summaries:
        rows.append(
            {
                "dataset": s["dataset"],
                "display_name": s["display_name"],
                "n_docs": s["n_docs"],
                "dup_docs": s["duplicate_docs"],
                "doc_tok_mean": s["doc_tokens_mean"],
                "doc_tok_median": s["doc_tokens_median"],
                "doc_tok_p95": s["doc_tokens_p95"],
                "train_q": s["splits"]["train"]["n_queries"],
                "dev_q": s["splits"]["dev"]["n_queries"],
                "test_q": s["splits"]["test"]["n_queries"],
                "test_qrels": s["splits"]["test"]["n_qrels"],
                "test_avg_rel": s["splits"]["test"]["avg_rel_per_query"],
                "test_frac_multi_rel": s["splits"]["test"]["frac_multi_relevant"],
                "allow_text_redistribution": s["allow_text_redistribution"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "audit_table.csv", index=False)

    plot_audit_figures(summaries, lengths_by_ds, qasper_positions)
    print("\n=== CORPUS AUDIT SUMMARY ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
