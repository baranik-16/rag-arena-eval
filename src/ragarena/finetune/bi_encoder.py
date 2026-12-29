"""From-scratch PyTorch contrastive bi-encoder fine-tuning (InfoNCE / MNRL + hard negatives)."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/processed/hf_cache").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ragarena.finetune.mining import MinedTriplet
from ragarena.retrieval.dense import DenseModelSpec, DenseRetriever
from ragarena.utils.seed import set_global_seed


class _TripletDataset(Dataset):
    def __init__(self, rows: list[tuple[str, str, str]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[str, str, str]:
        return self.rows[idx]


def _disable_hub_kernels(module: torch.nn.Module) -> None:
    """Prevent transformers v5+ from attempting online kernel hub downloads during .train()."""
    for sub in module.modules():
        if hasattr(sub, "set_use_kernels"):
            with contextlib.suppress(Exception):
                sub.set_use_kernels(False)
        if hasattr(sub, "_use_kernels"):
            sub._use_kernels = False  # noqa: SLF001


def _pool_and_norm(
    hidden: torch.Tensor, attention_mask: torch.Tensor, use_cls: bool
) -> torch.Tensor:
    if use_cls:
        pooled = hidden[:, 0]
    else:
        mask = attention_mask.unsqueeze(-1).type_as(hidden)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=-1)


def finetune_bi_encoder(
    base_spec: DenseModelSpec,
    triplets: Sequence[MinedTriplet],
    output_dir: Path,
    *,
    lr: float = 2e-5,
    epochs: int = 2,
    batch_size: int = 32,
    temperature_scale: float = 20.0,
    max_length: int = 256,
    seed: int = 42,
) -> tuple[Path, float]:
    """Fine-tune a bi-encoder with InfoNCE / MultipleNegativesRankingLoss + hard negatives."""
    from sentence_transformers import SentenceTransformer

    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    st_model = SentenceTransformer(base_spec.model_name, device=str(device), local_files_only=True)
    encoder = st_model[0].auto_model
    tokenizer = st_model[0].tokenizer
    pooling_mod = st_model[1]
    use_cls = bool(getattr(pooling_mod, "pooling_mode_cls_token", False)) and not bool(
        getattr(pooling_mod, "pooling_mode_mean_tokens", False)
    )
    _disable_hub_kernels(encoder)
    encoder.to(device)

    rows = [
        (
            f"{base_spec.query_prefix}{t.query_text}",
            f"{base_spec.passage_prefix}{t.pos_text}",
            f"{base_spec.passage_prefix}{t.neg_text}",
        )
        for t in triplets
    ]

    def _collate(batch: list[tuple[str, str, str]]):
        qs = [b[0] for b in batch]
        ps = [b[1] for b in batch]
        ns = [b[2] for b in batch]
        q_enc = tokenizer(qs, padding=True, truncation=True, max_length=96, return_tensors="pt")
        p_enc = tokenizer(
            ps + ns, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        return q_enc, p_enc

    loader = DataLoader(
        _TripletDataset(rows), batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=_collate
    )
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(loader) * epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.perf_counter()
    encoder.train()
    for _ in range(epochs):
        for q_enc, p_enc in loader:
            q_enc = {k: v.to(device) for k, v in q_enc.items()}
            p_enc = {k: v.to(device) for k, v in p_enc.items()}
            bsz = q_enc["input_ids"].size(0)
            targets = torch.arange(bsz, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                q_emb = _pool_and_norm(
                    encoder(**q_enc).last_hidden_state, q_enc["attention_mask"], use_cls
                )
                p_emb = _pool_and_norm(
                    encoder(**p_enc).last_hidden_state, p_enc["attention_mask"], use_cls
                )
                logits = (q_emb @ p_emb.T) * temperature_scale
                loss = F.cross_entropy(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    train_s = time.perf_counter() - t0
    encoder.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    st_model.save(str(output_dir))

    del st_model, encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir, train_s


def make_finetuned_retriever(
    checkpoint_dir: Path,
    base_spec: DenseModelSpec,
    key: str,
    batch_size: int = 128,
) -> DenseRetriever:
    """Wrap a saved fine-tuned bi-encoder checkpoint in our standard DenseRetriever."""
    spec = DenseModelSpec(
        key=key,
        model_name=str(checkpoint_dir),
        query_prefix=base_spec.query_prefix,
        passage_prefix=base_spec.passage_prefix,
        max_seq_length=base_spec.max_seq_length,
    )
    return DenseRetriever(spec, batch_size=batch_size)
