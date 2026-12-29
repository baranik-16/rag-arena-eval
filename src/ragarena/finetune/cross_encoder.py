"""Cross-encoder reranker fine-tuning via listwise InfoNCE ranking loss over (pos + hard negs)."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path("data/processed/hf_cache").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ragarena.finetune.bi_encoder import _disable_hub_kernels
from ragarena.finetune.mining import MinedGroup
from ragarena.utils.seed import set_global_seed


class _GroupDataset(Dataset):
    def __init__(self, groups: Sequence[MinedGroup]) -> None:
        self.groups = list(groups)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> MinedGroup:
        return self.groups[idx]


def finetune_cross_encoder(
    base_model_name: str,
    groups: Sequence[MinedGroup],
    output_dir: Path,
    *,
    lr: float = 1e-5,
    epochs: int = 2,
    groups_per_batch: int = 8,
    max_length: int = 384,
    seed: int = 42,
) -> tuple[Path, float]:
    """Fine-tune a cross-encoder with listwise Cross-Entropy loss over [pos, neg_1..neg_K]."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, local_files_only=True
    )
    _disable_hub_kernels(model)
    model.to(device)

    group_size = 1 + len(groups[0].neg_texts)

    def _collate(batch: list[MinedGroup]):
        qs: list[str] = []
        ps: list[str] = []
        for g in batch:
            qs.append(g.query_text)
            ps.append(g.pos_text)
            for nt in g.neg_texts:
                qs.append(g.query_text)
                ps.append(nt)
        enc = tokenizer(
            qs,
            ps,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return enc, len(batch)

    loader = DataLoader(
        _GroupDataset(groups),
        batch_size=groups_per_batch,
        shuffle=True,
        drop_last=True,
        collate_fn=_collate,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(loader) * epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for enc, n_groups in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            targets = torch.zeros(n_groups, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(**enc).logits.view(n_groups, group_size)
                loss = F.cross_entropy(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    train_s = time.perf_counter() - t0
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir, train_s
