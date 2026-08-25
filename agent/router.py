"""
Multi-LLM router powered by LiteLLM + OpenRouter.

``query_llm`` tries the requested (or default) model first, then falls back
across OpenAI, Gemini, Claude, and Llama providers if a call fails.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from litellm import completion

logger = logging.getLogger(__name__)

# Primary default via OpenRouter (override with LLM_MODEL in .env).
DEFAULT_MODEL = os.getenv("LLM_MODEL", "openrouter/openai/gpt-4o")

# Dynamic fallback chain: OpenAI → Gemini → Claude → Llama.
FALLBACK_MODELS: list[str] = [
    "openrouter/openai/gpt-4o",
    "openrouter/google/gemini-2.0-flash",
    "openrouter/anthropic/claude-3.5-sonnet",
    "openrouter/meta-llama/llama-3.1-70b-instruct",
]

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"


def _ensure_openrouter_key(api_key: str | None = None) -> str:
    """Resolve and export the OpenRouter key for LiteLLM."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    os.environ.setdefault("OPENROUTER_API_KEY", key)
    # LiteLLM's OpenRouter path also reads OPENAI_API_KEY for auth.
    os.environ.setdefault("OPENAI_API_KEY", key)
    return key


def _build_model_chain(preferred: str | None) -> list[str]:
    """Ordered unique model list: preferred first, then fallbacks."""
    chain: list[str] = []
    for name in [preferred or DEFAULT_MODEL, *FALLBACK_MODELS]:
        if name and name not in chain:
            chain.append(name)
    return chain


def _single_completion(
    prompt: str,
    model: str,
    temperature: float = 0.3,
    **kwargs: Any,
) -> str:
    """Execute one LiteLLM chat completion against OpenRouter."""
    response = completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        api_base=OPENROUTER_API_BASE,
        **kwargs,
    )
    content = response.choices[0].message.content
    return content if isinstance(content, str) else str(content)


def query_llm(
    prompt: str,
    model: str | None = None,
    *,
    temperature: float = 0.3,
    api_key: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Query an LLM via LiteLLM / OpenRouter with multi-provider fallback.

    Args:
        prompt: Full prompt text sent as a single user message.
        model: Preferred OpenRouter model id
            (e.g. ``openrouter/openai/gpt-4o`` or
            ``openrouter/google/gemini-2.0-flash``). Falls back across
            OpenAI, Gemini, Claude, and Llama if this (or later) calls fail.

    Returns:
        Dict with ``content`` (str), ``model`` (str used), and ``attempts`` (list).
    """
    _ensure_openrouter_key(api_key)
    chain = _build_model_chain(model)
    attempts: list[dict[str, str]] = []
    last_error: Exception | None = None

    for candidate in chain:
        try:
            content = _single_completion(
                prompt=prompt,
                model=candidate,
                temperature=temperature,
                **kwargs,
            )
            attempts.append({"model": candidate, "status": "ok"})
            return {
                "content": content,
                "model": candidate,
                "attempts": attempts,
            }
        except Exception as exc:  # noqa: BLE001 — provider errors vary by vendor
            last_error = exc
            logger.warning("LLM call failed for %s: %s", candidate, exc)
            attempts.append({"model": candidate, "status": f"error: {exc}"})

    raise RuntimeError(
        f"All LLM providers failed. Last error: {last_error}. Attempts: {attempts}"
    )
