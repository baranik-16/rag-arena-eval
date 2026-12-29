"""Phase 0 tests: seed determinism, YAML config loader/hasher, and cached LLM provider."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragarena.llm.provider import CachedLLMClient, LLMProvider, LLMResponse, NullLLMProvider
from ragarena.utils.config import config_hash, deep_merge, load_config, save_config
from ragarena.utils.seed import set_global_seed


class _CountingProvider(LLMProvider):
    def __init__(self) -> None:
        self.model_name = "counting-test-model"
        self.calls = 0

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=f"reply:{prompt}",
            model=self.model_name,
            prompt_tokens=10,
            completion_tokens=5,
            estimated_cost_usd=0.0001,
            latency_ms=1.5,
            cached=False,
        )


def test_global_seed_determinism() -> None:
    set_global_seed(42)
    a = np.random.rand(5)
    set_global_seed(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_config_load_merge_hash_and_save(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    exp = tmp_path / "exp.yaml"
    base.write_text("seed: 42\nnested:\n  a: 1\n  b: 2\n", encoding="utf-8")
    exp.write_text("nested:\n  b: 99\n", encoding="utf-8")

    cfg = load_config(exp, base_path=base, overrides={"extra": True})
    assert cfg["seed"] == 42
    assert cfg["nested"] == {"a": 1, "b": 99}
    assert cfg["extra"] is True

    h1 = config_hash(cfg)
    h2 = config_hash(deep_merge(cfg, {}))
    assert h1 == h2
    assert len(h1) == 12

    saved = save_config(cfg, tmp_path / "out" / "resolved.yaml")
    reloaded = load_config(saved)
    assert config_hash(reloaded) == h1


def test_cached_llm_client_caches_and_enforces_cap(tmp_path: Path) -> None:
    provider = _CountingProvider()
    client = CachedLLMClient(
        provider,
        cache_dir=tmp_path / "cache",
        max_calls=2,
        requests_per_minute=0,
    )

    r1 = client.generate("hello world")
    r2 = client.generate("hello world")
    assert r1.cached is False
    assert r2.cached is True
    assert r1.text == r2.text == "reply:hello world"
    assert provider.calls == 1
    assert client.cache_hits == 1

    client.generate("second prompt")
    assert provider.calls == 2

    with pytest.raises(RuntimeError, match="LLM call cap exceeded"):
        client.generate("third prompt")


def test_null_provider() -> None:
    null = NullLLMProvider(fixed_response="offline")
    resp = null.generate("test")
    assert resp.text == "offline"
    assert resp.estimated_cost_usd == 0.0
