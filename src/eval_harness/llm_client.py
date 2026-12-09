"""Async OpenAI-compatible client for Hugging Face Inference Router."""

from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol, Self

import httpx

DEFAULT_HF_BASE_URL = "https://router.huggingface.co/v1/chat/completions"


@dataclass(slots=True)
class ChatCompletionResult:
    content: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


class LLMClient(Protocol):
    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
    ) -> ChatCompletionResult: ...


class HFRouterClient:
    """Bounded-concurrency async client for HF Inference Router with retry/backoff."""

    def __init__(
        self,
        api_token: str | None = None,
        base_url: str = DEFAULT_HF_BASE_URL,
        max_concurrency: int = 6,
        timeout_seconds: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        token = api_token or os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "HF_TOKEN environment variable is required for live Hugging Face Inference Router calls."
            )
        self._token = token
        self._base_url = base_url
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
                "User-Agent": "eval-harness-ci/0.1.0",
            },
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
    ) -> ChatCompletionResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        last_exc: Exception | None = None
        async with self._semaphore:
            for attempt in range(self._max_retries + 1):
                t0 = time.perf_counter()
                try:
                    resp = await self._client.post(self._base_url, json=payload)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.replace(".", "", 1).isdigit()
                            else min(16.0, (2.0**attempt) * 0.75 + random.uniform(0.0, 0.5))
                        )
                        await asyncio.sleep(delay)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"] or ""
                    usage = data.get("usage") or {}
                    return ChatCompletionResult(
                        content=content,
                        model=str(data.get("model", model)),
                        latency_ms=round(latency_ms, 2),
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                    )
                except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                    last_exc = exc
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                        raise
                    if attempt >= self._max_retries:
                        raise
                    await asyncio.sleep(min(16.0, (2.0**attempt) * 0.75 + random.uniform(0.0, 0.5)))
        raise RuntimeError(f"HF Router request failed after retries: {last_exc}")
