"""LLM provider abstraction with disk caching, rate limiting, retries, and usage accounting."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by any LLMProvider."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False


class LLMProvider(ABC):
    """Minimal swappable LLM interface so Gemini or local readers share one contract."""

    model_name: str

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> LLMResponse:
        """Generate a completion for the given prompt."""


class NullLLMProvider(LLMProvider):
    """Offline stub provider used when no LLM API key is configured or in unit tests."""

    def __init__(self, model_name: str = "null-offline", fixed_response: str = "") -> None:
        self.model_name = model_name
        self.fixed_response = fixed_response

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> LLMResponse:
        return LLMResponse(
            text=self.fixed_response,
            model=self.model_name,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(self.fixed_response.split()),
            estimated_cost_usd=0.0,
            latency_ms=0.0,
            cached=False,
        )


class GeminiLLMProvider(LLMProvider):
    """Google Gemini API provider reading GEMINI_API_KEY exclusively from the environment."""

    # Approximate per-1M-token USD pricing for cost logging (updated when verified in Phase 7)
    PRICE_PER_1M: dict[str, tuple[float, float]] = {
        "gemini-2.5-flash-lite": (0.10, 0.40),
        "gemini-2.5-flash": (0.30, 2.50),
        "gemini-2.0-flash": (0.10, 0.40),
    }

    def __init__(self, model_name: str = "gemini-2.5-flash-lite") -> None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set in the environment. "
                "Set it in PowerShell with: $env:GEMINI_API_KEY = '<your-key>' "
                "(never commit or write keys to disk)."
            )
        from google import genai

        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = self.PRICE_PER_1M.get(self.model_name, (0.10, 0.40))
        return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> LLMResponse:
        from google.genai import types

        t0 = time.perf_counter()
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
        )
        resp = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = getattr(resp, "usage_metadata", None)
        p_toks = int(getattr(usage, "prompt_token_count", 0) or 0)
        c_toks = int(getattr(usage, "candidates_token_count", 0) or 0)
        text = (getattr(resp, "text", None) or "").strip()
        return LLMResponse(
            text=text,
            model=self.model_name,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            estimated_cost_usd=self._estimate_cost(p_toks, c_toks),
            latency_ms=latency_ms,
            cached=False,
        )


class CachedLLMClient:
    """Disk-cached, rate-limited, retry-with-backoff, call-capped wrapper around an LLMProvider."""

    def __init__(
        self,
        provider: LLMProvider,
        cache_dir: str | Path = "llm_cache",
        *,
        max_calls: int = 1500,
        requests_per_minute: float = 12.0,
        max_retries: int = 4,
        base_backoff_s: float = 2.0,
    ) -> None:
        self.provider = provider
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_calls = max_calls
        self.min_interval_s = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s

        self._lock = threading.Lock()
        self._last_call_ts: float = 0.0
        self.live_calls: int = 0
        self.cache_hits: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_cost_usd: float = 0.0

    def _cache_key(
        self,
        prompt: str,
        system_instruction: str | None,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.provider.model_name,
                "system_instruction": system_instruction or "",
                "prompt": prompt,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> LLMResponse:
        key = self._cache_key(prompt, system_instruction, temperature, max_output_tokens)
        path = self._cache_path(key)

        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            with self._lock:
                self.cache_hits += 1
            return LLMResponse(
                text=data["text"],
                model=data["model"],
                prompt_tokens=int(data.get("prompt_tokens", 0)),
                completion_tokens=int(data.get("completion_tokens", 0)),
                estimated_cost_usd=float(data.get("estimated_cost_usd", 0.0)),
                latency_ms=float(data.get("latency_ms", 0.0)),
                cached=True,
            )

        with self._lock:
            if self.live_calls >= self.max_calls:
                raise RuntimeError(
                    f"LLM call cap exceeded ({self.live_calls}/{self.max_calls}). "
                    "Increase max_calls explicitly if intended."
                )
            elapsed = time.monotonic() - self._last_call_ts
            if self.min_interval_s > 0 and elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_call_ts = time.monotonic()

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.provider.generate(
                    prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                time.sleep(self.base_backoff_s * (2**attempt))
        else:
            raise RuntimeError(f"Unreachable retry error: {last_exc}")

        path.write_text(json.dumps(asdict(resp), ensure_ascii=False, indent=2), encoding="utf-8")
        with self._lock:
            self.live_calls += 1
            self.total_prompt_tokens += resp.prompt_tokens
            self.total_completion_tokens += resp.completion_tokens
            self.total_cost_usd += resp.estimated_cost_usd
        return resp

    def usage_summary(self) -> dict[str, Any]:
        """Return token, cost, and cache efficiency summary for logging."""
        return {
            "model": self.provider.model_name,
            "live_calls": self.live_calls,
            "cache_hits": self.cache_hits,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }
