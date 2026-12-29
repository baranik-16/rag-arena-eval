"""Unified random seed utility for reproducible experiments."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED: int = 42


def set_global_seed(seed: int = DEFAULT_SEED, deterministic_torch: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Args:
        seed: Integer random seed (defaults to 42).
        deterministic_torch: If True, enforce deterministic cuDNN/PyTorch ops
            (may slightly reduce GPU throughput).

    Returns:
        The seed value applied.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
