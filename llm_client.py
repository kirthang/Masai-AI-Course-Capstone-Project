"""Reliable client for the supplied offline chat-completion mock or a live endpoint."""

from __future__ import annotations

import os
import time
import warnings
from typing import Any

import mock_llm
import requests


BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LAST_FINISH_REASON: str | None = None
CLIENT_STATS = {"post_calls": 0, "rate_limits_recovered": 0}


class LLMClientError(RuntimeError):
    """Raised when the chat endpoint returns a non-retryable response."""


def reset_client_stats() -> None:
    """Reset counters used to document calls and successfully recovered rate limits."""
    CLIENT_STATS["post_calls"] = 0
    CLIENT_STATS["rate_limits_recovered"] = 0


def get_last_finish_reason() -> str | None:
    """Return the finish reason from the most recent successful completion."""
    return LAST_FINISH_REASON


def _endpoint_configuration() -> tuple[object, str, dict[str, str]]:
    """Return the post callable, URL, and safe headers for mock or live mode."""
    if os.getenv("LLM_MODE", "mock").lower() == "live":
        api_key = os.getenv("LLM_API_KEY")
        url = os.getenv("LLM_URL")
        if not api_key or not url:
            raise LLMClientError("LLM_MODE=live requires non-empty LLM_API_KEY and LLM_URL environment variables")
        return requests.post, url, {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    return mock_llm.post, mock_llm.URL, {"Authorization": "Bearer offline-demo", "Content-Type": "application/json"}


def call_llm(messages: list[dict[str, str]], temperature: float = 0.0, max_tokens: int = 300) -> str:
    """Call the configured chat endpoint, retrying only rate limits up to three times.

    Successful calls return only message text. A `length` finish reason is retained for
    inspection and emits a warning so callers know a completion was truncated.
    """
    global LAST_FINISH_REASON
    post, url, headers = _endpoint_configuration()
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for retry_number in range(4):
        response = post(url, headers=headers, json=payload)
        CLIENT_STATS["post_calls"] += 1
        if response.status_code == 200:
            choice = response.json()["choices"][0]
            LAST_FINISH_REASON = choice["finish_reason"]
            if LAST_FINISH_REASON == "length":
                warnings.warn("LLM completion stopped because max_tokens was reached", stacklevel=2)
            return choice["message"]["content"]
        if response.status_code == 429 and retry_number < 3:
            CLIENT_STATS["rate_limits_recovered"] += 1
            time.sleep(BASE_DELAY * 2**retry_number)
            continue
        if response.status_code in {400, 401, 404}:
            raise LLMClientError(f"Chat request failed with status {response.status_code}: {response.text}")
        if response.status_code == 429:
            raise LLMClientError("Chat request remained rate limited after three retries")
        raise LLMClientError(f"Unexpected chat response status {response.status_code}: {response.text}")
    raise LLMClientError("Chat retry loop ended unexpectedly")
