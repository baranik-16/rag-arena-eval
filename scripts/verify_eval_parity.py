"""Verify from-scratch retrieval metrics against ranx on synthetic and real runs."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("IR_DATASETS_HOME", str(Path("data/processed/.ir_datasets").resolve()))

from ranx import Qrels, Run
from ranx import evaluate as ranx_evaluate

from ragarena.data.loaders import RAW_ROOT, load_dataset
from ragarena.evaluation.retrieval_metrics import (
    average_precision,
    evaluate_run,
    ndcg_at_k,
    sort_run_scores,
)

OUT_PATH = Path("results/eval_parity_report.json")


def _build_random_case(seed: int = 42, n_queries: int = 80, n_docs: int = 50, graded: bool = True):
    rng = random.Random(seed)
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, dict[str, float]] = {}
    doc_ids = [f"d{i:03d}" for i in range(n_docs)]
    for qi in range(n_queries):
        qid = f"q{qi:03d}"
        n_rel = rng.randint(1, 6)
        rel_docs = rng.sample(doc_ids, n_rel)
        qrels[qid] = {d: (rng.randint(1, 3) if graded else 1) for d in rel_docs}
        # Distinct scores (no ties) so ranking order is unambiguous across libraries
        retrieved = rng.sample(doc_ids, rng.randint(10, 30))
        scores = sorted([rng.uniform(0.01, 10.0) for _ in retrieved], reverse=True)
        run[qid] = {d: float(s) for d, s in zip(retrieved, scores, strict=True)}
    return qrels, run


def _build_real_dataset_run(dataset_name: str, seed: int = 42):
    bundle = load_dataset(dataset_name, raw_root=RAW_ROOT)
    rng = random.Random(seed)
    all_docs = list(bundle.corpus.keys())
    qrels = bundle.qrels["test"]
    run: dict[str, dict[str, float]] = {}
    for qid, rels in qrels.items():
        # Mix some gold docs and random negatives with distinct scores
        gold_sample = [d for d in rels if rng.random() < 0.7]
        neg_sample = rng.sample(all_docs, min(40, len(all_docs)))
        candidates = list(dict.fromkeys(gold_sample + neg_sample))[:50]
        rng.shuffle(candidates)
        run[qid] = {d: float(100.0 - idx * 0.73) for idx, d in enumerate(candidates)}
    return qrels, run


def compare_against_ranx(
    label: str,
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
) -> dict[str, object]:
    our_macro, _ = evaluate_run(qrels, run, ks=(1, 3, 5, 10, 20), gain_type="exponential")
    # Also compute linear-gain nDCG@10 and map@10 for direct parity with ranx's default ndcg@10
    linear_ndcg10 = sum(
        ndcg_at_k(sort_run_scores(run.get(qid, {})), qr, k=10, gain_type="linear")
        for qid, qr in qrels.items()
    ) / len(qrels)
    map10 = sum(
        average_precision(sort_run_scores(run.get(qid, {})), qr, k=10) for qid, qr in qrels.items()
    ) / len(qrels)

    rx_qrels = Qrels(qrels)
    rx_run = Run(run)
    rx_metrics = [
        "ndcg@10",
        "ndcg_burges@10",
        "mrr@10",
        "map@10",
        "map@100",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@20",
        "hit_rate@5",
        "hit_rate@10",
    ]
    rx_res = ranx_evaluate(rx_qrels, rx_run, rx_metrics, make_comparable=True)

    pairs = {
        "ndcg_burges@10 (exponential)": (our_macro["ndcg@10"], float(rx_res["ndcg_burges@10"])),
        "ndcg@10 (linear)": (linear_ndcg10, float(rx_res["ndcg@10"])),
        "mrr@10": (our_macro["mrr@10"], float(rx_res["mrr@10"])),
        "map@10": (map10, float(rx_res["map@10"])),
        "map@100": (our_macro["map@100"], float(rx_res["map@100"])),
        "recall@1": (our_macro["recall@1"], float(rx_res["recall@1"])),
        "recall@5": (our_macro["recall@5"], float(rx_res["recall@5"])),
        "recall@10": (our_macro["recall@10"], float(rx_res["recall@10"])),
        "recall@20": (our_macro["recall@20"], float(rx_res["recall@20"])),
        "success@5 (hit_rate@5)": (our_macro["success@5"], float(rx_res["hit_rate@5"])),
        "success@10 (hit_rate@10)": (our_macro["success@10"], float(rx_res["hit_rate@10"])),
    }

    diffs = {}
    max_abs_diff = 0.0
    for metric, (ours, ref) in pairs.items():
        diff = abs(ours - ref)
        max_abs_diff = max(max_abs_diff, diff)
        diffs[metric] = {
            "ragarena": round(ours, 8),
            "ranx": round(ref, 8),
            "abs_diff": diff,
        }

    return {
        "case": label,
        "n_queries": len(qrels),
        "max_abs_diff": max_abs_diff,
        "passed_1e-6": max_abs_diff <= 1e-6,
        "metrics": diffs,
    }


def main() -> None:
    reports = []
    q_syn, r_syn = _build_random_case(seed=42, n_queries=100, graded=True)
    reports.append(compare_against_ranx("synthetic_graded_100q", q_syn, r_syn))

    q_bin, r_bin = _build_random_case(seed=99, n_queries=100, graded=False)
    reports.append(compare_against_ranx("synthetic_binary_100q", q_bin, r_bin))

    if (RAW_ROOT / "scifact").exists():
        q_sf, r_sf = _build_real_dataset_run("scifact", seed=42)
        reports.append(compare_against_ranx("real_scifact_test_300q", q_sf, r_sf))

    if (RAW_ROOT / "nfcorpus").exists():
        q_nf, r_nf = _build_real_dataset_run("nfcorpus", seed=42)
        reports.append(compare_against_ranx("real_nfcorpus_test_323q_graded", q_nf, r_nf))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    for rep in reports:
        print(
            f"[PARITY] {rep['case']}: n={rep['n_queries']} "
            f"max_abs_diff={rep['max_abs_diff']:.2e} passed={rep['passed_1e-6']}"
        )
        assert rep["passed_1e-6"], f"Parity check failed for {rep['case']}"


if __name__ == "__main__":
    main()
