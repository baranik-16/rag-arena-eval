"""Seeded Optuna hyperparameter studies (TPE + MedianPruner + SQLite) strictly on dev splits."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import optuna

from ragarena.evaluation import evaluate_run
from ragarena.fusion.fusion import reciprocal_rank_fusion, weighted_score_fusion
from ragarena.retrieval.bm25 import BM25Retriever

optuna.logging.set_verbosity(optuna.logging.WARNING)


def run_optuna_bm25_study(
    dataset: str,
    bm25: BM25Retriever,
    dev_queries: Mapping[str, str],
    dev_qrels: Mapping[str, Mapping[str, int]],
    *,
    n_trials: int = 40,
    seed: int = 42,
    storage_path: Path = Path("data/processed/optuna.db"),
) -> dict[str, Any]:
    """Tune BM25 (k1, b) on a single dataset's dev split with seeded TPE."""
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{storage_path.resolve().as_posix()}"
    study = optuna.create_study(
        study_name=f"bm25_{dataset}_s{seed}",
        storage=storage_url,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(),
        load_if_exists=False,
    )

    def _objective(trial: optuna.Trial) -> float:
        k1 = trial.suggest_float("k1", 0.3, 2.5)
        b = trial.suggest_float("b", 0.1, 1.0)
        bm25.set_params(k1=k1, b=b)
        run, _ = bm25.search_batch(dev_queries, top_k=20)
        macro, _ = evaluate_run(dev_qrels, run, ks=(10,))
        return float(macro["ndcg@10"])

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    return {
        "study_name": study.study_name,
        "dataset": dataset,
        "n_trials": n_trials,
        "best_dev_ndcg@10": round(float(study.best_value), 5),
        "best_params": {k: round(float(v), 4) for k, v in study.best_params.items()},
    }


def run_optuna_hybrid_study(
    dev_qrels_by_ds: Mapping[str, Mapping[str, Mapping[str, int]]],
    dev_runs_by_ds: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    *,
    n_trials: int = 40,
    seed: int = 42,
    storage_path: Path = Path("data/processed/optuna.db"),
) -> dict[str, Any]:
    """Jointly tune encoder, fusion method, RRF k / weighted alpha on macro dev nDCG@10."""
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{storage_path.resolve().as_posix()}"
    study_name = f"hybrid_macro_s{seed}"
    with contextlib.suppress(KeyError):
        optuna.delete_study(study_name=study_name, storage=storage_url)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )

    datasets = list(dev_qrels_by_ds.keys())
    encoders = ["dense_minilm", "dense_bge_small", "dense_e5_small", "dense_gte_small"]

    def _objective(trial: optuna.Trial) -> float:
        encoder = trial.suggest_categorical("encoder", encoders)
        fusion = trial.suggest_categorical("fusion", ["rrf", "minmax", "zscore"])
        rrf_k = trial.suggest_int("rrf_k", 5, 100) if fusion == "rrf" else 60
        alpha = trial.suggest_float("alpha_bm25", 0.05, 0.90) if fusion != "rrf" else 0.5

        scores: list[float] = []
        for step, ds in enumerate(datasets):
            bm25_r = dev_runs_by_ds[ds]["bm25_default"]
            dense_r = dev_runs_by_ds[ds][encoder]
            if fusion == "rrf":
                fused, _ = reciprocal_rank_fusion([bm25_r, dense_r], k=rrf_k, top_k=100)
            else:
                fused, _ = weighted_score_fusion(
                    bm25_r, dense_r, alpha=alpha, norm=fusion, top_k=100  # type: ignore[arg-type]
                )
            macro, _ = evaluate_run(dev_qrels_by_ds[ds], fused, ks=(10,))
            scores.append(float(macro["ndcg@10"]))
            trial.report(sum(scores) / len(scores), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return sum(scores) / len(scores)

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    trials_history = [
        {
            "trial": t.number,
            "value": round(float(t.value), 5) if t.value is not None else None,
            "state": str(t.state.name),
            "params": t.params,
        }
        for t in study.trials
    ]
    return {
        "study_name": study.study_name,
        "n_trials": n_trials,
        "best_dev_macro_ndcg@10": round(float(study.best_value), 5),
        "best_params": dict(study.best_params),
        "trials": trials_history,
    }
