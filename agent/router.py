"""
Multi-LLM router powered by LiteLLM + OpenRouter.

LiteLLM normalizes chat-completion calls across providers. With OpenRouter
configured as the backend, you can switch models by changing LLM_MODEL
without touching call sites.
"""

from __future__ import annotations

import os
from typing import Any

from litellm import completion


class LLMRouter:
    """Route prompts to one or more OpenRouter-hosted models via LiteLLM."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str | None = None,
    ) -> None:
        # OpenRouter keys are passed to LiteLLM as the OpenAI-compatible API key.
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
            )

        # LiteLLM uses OPENAI_API_KEY for OpenRouter when api_base points there;
        # setting both keeps the setup explicit for operators.
        os.environ.setdefault("OPENROUTER_API_KEY", key)
        os.environ.setdefault("OPENAI_API_KEY", key)

        # Default to a capable, cost-effective OpenRouter model.
        self.default_model = default_model or os.getenv(
            "LLM_MODEL",
            "openrouter/openai/gpt-4o-mini",
        )
        self.api_base = "https://openrouter.ai/api/v1"

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> str:
        """
        Send a chat-completion request and return the assistant text.

        ``model`` overrides the instance default (useful for A/B routing).
        """
        response = completion(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
            api_base=self.api_base,
            **kwargs,
        )
        choice = response.choices[0]
        content = choice.message.content
        return content if isinstance(content, str) else str(content)

    def answer_with_context(
        self,
        question: str,
        context: str,
        model: str | None = None,
    ) -> str:
        """Build a grounded system prompt from memory/search context and answer."""
        system = (
            "You are a helpful self-learning AI agent. "
            "Use the provided context when it is relevant. "
            "If the context is incomplete, say what is uncertain. "
            "Be concise and accurate."
        )
        user_content = question
        if context.strip():
            user_content = f"{context.strip()}\n\nUser question: {question}"

        return self.chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            model=model,
        )
