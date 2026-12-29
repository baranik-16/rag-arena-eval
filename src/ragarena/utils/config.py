"""YAML configuration loading, merging, saving, and canonical hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_config(
    config_path: str | Path,
    base_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML config, optionally merging over a base config and runtime overrides."""
    config: dict[str, Any] = {}
    if base_path is not None:
        with Path(base_path).open("r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh) or {}

    with Path(config_path).open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    config = deep_merge(config, loaded)

    if overrides:
        config = deep_merge(config, overrides)

    return config


def save_config(config: dict[str, Any], path: str | Path) -> Path:
    """Persist a resolved experiment config as YAML alongside its results."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=True, allow_unicode=True)
    return out


def config_hash(config: dict[str, Any], length: int = 12) -> str:
    """Compute a deterministic SHA-256 hex digest of a config dictionary."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]
