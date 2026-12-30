"""Learned query routing: cheap query + first-stage feature extraction, Ridge/LGBM/MLP routers."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

STRATEGIES: tuple[str, ...] = (
    "bm25_default",
    "dense_bge_small",
    "hybrid_zscore_bge",
    "hybrid_rrf_bge_rerank",
)

STRATEGY_LABELS: dict[str, str] = {
    "bm25_default": "Lexical (BM25)",
    "dense_bge_small": "Dense (BGE-small)",
    "hybrid_zscore_bge": "Hybrid (Z-Score)",
    "hybrid_rrf_bge_rerank": "Hybrid + Rerank",
}

_WH_WORDS = frozenset({"what", "who", "whom", "whose", "which", "where", "when", "why", "how"})
_COMP_WORDS = frozenset({"both", "either", "same", "different", "more", "less", "than", "between", "compare", "versus", "vs"})
_WORD_RE = re.compile(r"[A-Za-z0-9]+")

TEXT_FEATURE_NAMES: tuple[str, ...] = (
    "n_tokens",
    "n_chars",
    "avg_word_len",
    "has_qmark",
    "is_wh_question",
    "has_digits",
    "upper_ratio",
    "cap_entity_count",
    "has_comparison_cue",
    "unique_token_ratio",
    "starts_with_wh",
    "has_hyphen_or_acronym",
)

STAGE1_FEATURE_NAMES: tuple[str, ...] = (
    "bm25_top1",
    "bm25_gap_1_2",
    "bm25_gap_1_10",
    "bm25_std",
    "bm25_ratio_1_5",
    "dense_top1",
    "dense_gap_1_2",
    "dense_gap_1_10",
    "dense_std",
    "bm25_dense_jaccard_10",
    "bm25_dense_top1_agree",
)


def extract_text_features(query: str) -> np.ndarray:
    """Zero-retrieval-cost linguistic & structural query features (12 features)."""
    clean = query.strip()
    words = _WORD_RE.findall(clean)
    n_tok = len(words)
    n_chars = len(clean)
    avg_len = float(np.mean([len(w) for w in words])) if words else 0.0
    low_words = [w.lower() for w in words]

    has_qmark = 1.0 if "?" in clean else 0.0
    is_wh = 1.0 if any(w in _WH_WORDS for w in low_words) else 0.0
    starts_wh = 1.0 if (low_words and low_words[0] in _WH_WORDS) else 0.0
    has_digits = 1.0 if any(ch.isdigit() for ch in clean) else 0.0
    upper_cnt = sum(1 for ch in clean if ch.isupper())
    upper_ratio = upper_cnt / max(1, n_chars)
    cap_entities = sum(1 for idx, w in enumerate(words) if idx > 0 and w[0].isupper())
    has_comp = 1.0 if any(w in _COMP_WORDS for w in low_words) else 0.0
    uniq_ratio = len(set(low_words)) / max(1, n_tok)
    has_tech = 1.0 if ("-" in clean or any(w.isupper() and len(w) >= 2 for w in words)) else 0.0

    return np.array(
        [
            float(n_tok),
            float(n_chars),
            avg_len,
            has_qmark,
            is_wh,
            has_digits,
            upper_ratio,
            float(cap_entities),
            has_comp,
            uniq_ratio,
            starts_wh,
            has_tech,
        ],
        dtype=np.float32,
    )


def extract_stage1_features(
    bm25_scores: Mapping[str, float],
    dense_scores: Mapping[str, float],
) -> np.ndarray:
    """Cheap first-stage score-distribution & retriever-agreement signals (11 features)."""
    b_items = sorted(bm25_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    d_items = sorted(dense_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]

    b_vals = [float(v) for _, v in b_items]
    d_vals = [float(v) for _, v in d_items]

    b_top1 = b_vals[0] if b_vals else 0.0
    b_gap12 = (b_vals[0] - b_vals[1]) if len(b_vals) >= 2 else b_top1
    b_gap110 = (b_vals[0] - b_vals[-1]) if len(b_vals) >= 2 else 0.0
    b_std = float(np.std(b_vals)) if len(b_vals) >= 2 else 0.0
    b_ratio15 = b_top1 / max(1e-6, b_vals[min(4, len(b_vals) - 1)]) if b_vals else 0.0

    d_top1 = d_vals[0] if d_vals else 0.0
    d_gap12 = (d_vals[0] - d_vals[1]) if len(d_vals) >= 2 else 0.0
    d_gap110 = (d_vals[0] - d_vals[-1]) if len(d_vals) >= 2 else 0.0
    d_std = float(np.std(d_vals)) if len(d_vals) >= 2 else 0.0

    b_set = {k for k, _ in b_items}
    d_set = {k for k, _ in d_items}
    union = len(b_set | d_set)
    jacc = len(b_set & d_set) / union if union > 0 else 0.0
    top1_agree = 1.0 if (b_items and d_items and b_items[0][0] == d_items[0][0]) else 0.0

    return np.array(
        [b_top1, b_gap12, b_gap110, b_std, b_ratio15, d_top1, d_gap12, d_gap110, d_std, jacc, top1_agree],
        dtype=np.float32,
    )


def select_strategy_with_penalty(
    pred_quality: np.ndarray,
    strategy_latencies_ms: Sequence[float],
    *,
    latency_lambda: float = 0.0,
) -> np.ndarray:
    """Pick argmax_s (E[nDCG@10 | q, s] - lambda * latency_ms(s) / 100.0) per query."""
    lat_pen = (np.asarray(strategy_latencies_ms, dtype=np.float64) / 100.0) * latency_lambda
    utility = pred_quality - lat_pen[None, :]
    return np.argmax(utility, axis=1)


class MultiOutputUtilityRouter:
    """Predicts expected nDCG@10 per strategy using Ridge or LightGBM on tabular + PCA embeddings."""

    def __init__(
        self,
        model_type: str = "lightgbm",
        *,
        n_pca: int = 24,
        seed: int = 42,
    ) -> None:
        self.model_type = model_type
        self.n_pca = n_pca
        self.seed = seed
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.models: list[Any] = []
        self.feature_names: list[str] = []

    def _transform_x(
        self, tab_x: np.ndarray, embs: np.ndarray | None, *, fit: bool
    ) -> np.ndarray:
        tab_s = self.scaler.fit_transform(tab_x) if fit else self.scaler.transform(tab_x)

        if embs is None or self.n_pca <= 0:
            return tab_s

        if fit:
            k = min(self.n_pca, embs.shape[1], max(1, embs.shape[0] - 1))
            self.pca = PCA(n_components=k, random_state=self.seed)
            emb_p = self.pca.fit_transform(embs)
        else:
            assert self.pca is not None
            emb_p = self.pca.transform(embs)
        return np.hstack([tab_s, emb_p])

    def fit(
        self,
        tab_x: np.ndarray,
        y_quality: np.ndarray,
        *,
        embs: np.ndarray | None = None,
        tab_feature_names: Sequence[str] | None = None,
    ) -> MultiOutputUtilityRouter:
        x_full = self._transform_x(tab_x, embs, fit=True)
        base_names = list(tab_feature_names) if tab_feature_names else [f"f{i}" for i in range(tab_x.shape[1])]
        pca_names = [f"emb_pca_{i}" for i in range(x_full.shape[1] - len(base_names))]
        self.feature_names = base_names + pca_names

        self.models = []
        for s_idx in range(y_quality.shape[1]):
            if self.model_type == "ridge":
                m = Ridge(alpha=10.0, random_state=self.seed)
            else:
                m = LGBMRegressor(
                    n_estimators=120,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.seed + s_idx,
                    verbose=-1,
                )
            m.fit(x_full, y_quality[:, s_idx])
            self.models.append(m)
        return self

    def predict_quality(self, tab_x: np.ndarray, *, embs: np.ndarray | None = None) -> np.ndarray:
        x_full = self._transform_x(tab_x, embs, fit=False)
        preds = [m.predict(x_full) for m in self.models]
        return np.column_stack(preds)

    def feature_importances(self) -> list[dict[str, Any]]:
        if not self.models or self.model_type != "lightgbm":
            return []
        imp = np.mean([m.feature_importances_ for m in self.models], axis=0)
        total = float(imp.sum()) or 1.0
        rows = [
            {"feature": name, "importance": round(float(val / total), 5)}
            for name, val in zip(self.feature_names, imp, strict=True)
        ]
        rows.sort(key=lambda r: -r["importance"])
        return rows


class MLPUtilityRouter:
    """Small 2-layer PyTorch MLP predicting expected nDCG@10 from full embeddings + tabular signals."""

    def __init__(self, *, hidden_dim: int = 128, epochs: int = 25, lr: float = 1e-3, seed: int = 42) -> None:
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.scaler = StandardScaler()
        self.net: nn.Module | None = None

    def fit(self, tab_x: np.ndarray, embs: np.ndarray, y_quality: np.ndarray) -> MLPUtilityRouter:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        x_tab = self.scaler.fit_transform(tab_x)
        x_all = np.hstack([x_tab, embs]).astype(np.float32)
        y_all = y_quality.astype(np.float32)

        in_dim = x_all.shape[1]
        out_dim = y_all.shape[1]
        net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
        ).to(device)

        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-2)
        loss_fn = nn.MSELoss()

        x_t = torch.from_numpy(x_all).to(device)
        y_t = torch.from_numpy(y_all).to(device)
        bsz = 128
        n = len(x_all)
        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=device)
            for i in range(0, n, bsz):
                idx = perm[i : i + bsz]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(x_t[idx]), y_t[idx])
                loss.backward()
                opt.step()

        net.eval()
        self.net = net.cpu()
        return self

    @torch.no_grad()
    def predict_quality(self, tab_x: np.ndarray, embs: np.ndarray) -> np.ndarray:
        assert self.net is not None
        x_tab = self.scaler.transform(tab_x)
        x_all = np.hstack([x_tab, embs]).astype(np.float32)
        return self.net(torch.from_numpy(x_all)).numpy()


def evaluate_routing_choices(
    chosen_idx: np.ndarray,
    true_quality: np.ndarray,
    strategy_latencies_ms: Sequence[float],
    *,
    best_single_idx: int,
) -> dict[str, Any]:
    """Compute routed nDCG@10, regret vs oracle, latency savings, and strategy distribution."""
    n = len(chosen_idx)
    lat_arr = np.asarray(strategy_latencies_ms, dtype=np.float64)

    routed_q = true_quality[np.arange(n), chosen_idx]
    routed_lat = lat_arr[chosen_idx]
    oracle_idx = np.argmax(true_quality, axis=1)
    oracle_q = true_quality[np.arange(n), oracle_idx]
    best_single_q = true_quality[:, best_single_idx]

    mean_routed = float(routed_q.mean())
    mean_single = float(best_single_q.mean())
    mean_oracle = float(oracle_q.mean())
    gap = max(1e-9, mean_oracle - mean_single)

    dist = {
        STRATEGIES[s]: round(float(np.mean(chosen_idx == s)), 4)
        for s in range(len(STRATEGIES))
    }

    return {
        "ndcg@10": round(mean_routed, 5),
        "best_single_ndcg@10": round(mean_single, 5),
        "oracle_ndcg@10": round(mean_oracle, 5),
        "delta_vs_best_single": round(mean_routed - mean_single, 5),
        "regret_vs_oracle": round(mean_oracle - mean_routed, 5),
        "oracle_gap_closed_pct": round(((mean_routed - mean_single) / gap) * 100.0, 2),
        "mean_latency_ms": round(float(routed_lat.mean()), 2),
        "latency_savings_vs_rerank_pct": round((1.0 - float(routed_lat.mean()) / lat_arr[-1]) * 100.0, 2),
        "strategy_distribution": dist,
        "per_query_ndcg": routed_q,
    }
