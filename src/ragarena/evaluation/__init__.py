"""From-scratch retrieval, RAG, and statistical evaluation library."""

from ragarena.evaluation.rag_metrics import (
    citation_metrics,
    context_precision_at_k,
    context_recall_at_k,
    exact_match,
    normalize_answer,
    token_f1,
)
from ragarena.evaluation.retrieval_metrics import (
    average_precision,
    deduplicate_ranking,
    evaluate_run,
    full_support_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    sort_run_scores,
    success_at_k,
)
from ragarena.evaluation.stats import (
    BootstrapCI,
    bootstrap_ci,
    compare_systems,
    holm_bonferroni,
    paired_bootstrap_test,
    paired_effect_sizes,
    wilcoxon_paired_test,
    win_tie_loss,
)

__all__ = [
    "BootstrapCI",
    "average_precision",
    "bootstrap_ci",
    "citation_metrics",
    "compare_systems",
    "context_precision_at_k",
    "context_recall_at_k",
    "deduplicate_ranking",
    "evaluate_run",
    "exact_match",
    "full_support_recall_at_k",
    "holm_bonferroni",
    "mrr_at_k",
    "ndcg_at_k",
    "normalize_answer",
    "paired_bootstrap_test",
    "paired_effect_sizes",
    "recall_at_k",
    "sort_run_scores",
    "success_at_k",
    "token_f1",
    "wilcoxon_paired_test",
    "win_tie_loss",
]
