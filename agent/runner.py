"""
AgentRunner — orchestrates memory, multi-LLM routing, and web search.

Workflow per user question:
  1. Check ChromaDB memory (``recall_context``)
  2. Query the selected model with memory context (``query_llm``)
  3. If the model signals incomplete / live-data need, run ``web_search``
  4. Re-query with web context, then ``store_memory`` the final answer
  5. Return the answer to the caller
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agent.memory import (
    format_memory_context,
    init_memory,
    recall_context,
    store_memory,
)
from agent.router import DEFAULT_MODEL, query_llm
from agent.search import format_search_context, web_search

logger = logging.getLogger(__name__)

# Model should emit this token when memory alone is not enough.
NEED_WEB_TOKEN = "[NEED_WEB_SEARCH]"

SYSTEM_INSTRUCTIONS = f"""You are a self-learning AI agent.
Use the provided memory context when it helps answer the user.
If the context is incomplete, outdated, or the question needs live/current data,
respond with ONLY the token {NEED_WEB_TOKEN} on the first line, then a short
reason on the second line. Do not invent live facts.
Otherwise, answer clearly and concisely using the context."""


class AgentRunner:
    """Connects ChromaDB memory, LiteLLM routing, and Tavily web search."""

    def __init__(
        self,
        *,
        default_model: str | None = None,
        enable_web: bool = True,
        persist_memory: bool = True,
        memory_limit: int = 3,
    ) -> None:
        self.default_model = default_model or DEFAULT_MODEL
        self.enable_web = enable_web
        self.persist_memory = persist_memory
        self.memory_limit = memory_limit
        # Ensure persistent ChromaDB client is ready.
        init_memory()

    def run(
        self,
        user_query: str,
        model: str | None = None,
        *,
        use_web: bool | None = None,
        remember: bool | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute the full self-learning workflow for ``user_query``.

        Returns a dict with ``answer``/``response``, ``model``/``model_used``,
        ``retrieved_memories``, ``sources``, ``web_hits``, and ``remembered``.
        """
        query = user_query.strip()
        if not query:
            raise ValueError("user_query must not be empty")

        selected_model = model or self.default_model
        allow_web = self.enable_web if use_web is None else use_web
        allow_persist = self.persist_memory if remember is None else remember
        sources: list[str] = []
        web_hits = 0

        # 1) Check ChromaDB memory.
        memories = recall_context(query, limit=self.memory_limit)
        memory_block = format_memory_context(memories)
        if memories:
            sources.append("memory")

        # 2) Query selected model with memory context.
        first_prompt = self._build_prompt(query, memory_block, web_block="")
        first = query_llm(first_prompt, model=selected_model)
        draft = first["content"].strip()
        used_model = first["model"]

        # 3) If info incomplete / live data needed, trigger web search.
        if allow_web and self._needs_web_search(draft, memories):
            logger.info("Triggering web search for query: %s", query)
            try:
                hits = web_search(query)
            except ValueError as exc:
                # Missing TAVILY_API_KEY — keep the draft answer if usable.
                logger.warning("Web search unavailable: %s", exc)
                hits = []

            web_hits = len(hits)
            web_block = format_search_context(hits)
            if hits:
                sources.append("web")
                second_prompt = self._build_prompt(
                    query,
                    memory_block=memory_block,
                    web_block=web_block,
                    force_answer=True,
                )
                second = query_llm(second_prompt, model=selected_model)
                draft = second["content"].strip()
                used_model = second["model"]
            else:
                # Strip the NEED_WEB token if search returned nothing.
                draft = self._strip_need_web(draft) or draft

        answer = self._strip_need_web(draft).strip() or draft

        # 4) Save output into ChromaDB for future recalls.
        remembered = False
        if allow_persist and answer:
            fact = f"Q: {query}\nA: {answer}"
            source = f"agent_output:{user_id}" if user_id else "agent_output"
            store_memory(fact, source=source)
            remembered = True

        # 5) Return final answer to user.
        return {
            "answer": answer,
            "response": answer,
            "model": used_model,
            "model_used": used_model,
            "retrieved_memories": memories,
            "sources": sources,
            "memory_hits": len(memories),
            "web_hits": web_hits,
            "remembered": remembered,
        }

    def _build_prompt(
        self,
        user_query: str,
        memory_block: str,
        web_block: str,
        *,
        force_answer: bool = False,
    ) -> str:
        parts = [SYSTEM_INSTRUCTIONS]
        if force_answer:
            parts.append(
                "Web results are provided below. Answer the user now; "
                f"do NOT emit {NEED_WEB_TOKEN}."
            )
        if memory_block:
            parts.append(memory_block)
        if web_block:
            parts.append(web_block)
        parts.append(f"User question: {user_query}")
        return "\n\n".join(parts)

    @staticmethod
    def _needs_web_search(draft: str, memories: list[dict[str, Any]]) -> bool:
        """Detect explicit model signal or empty/weak memory + uncertain draft."""
        if NEED_WEB_TOKEN in draft:
            return True
        # Heuristic: no useful memory and model admits uncertainty.
        if not memories and re.search(
            r"\b(i (don'?t|do not) know|cannot find|no (information|data|context)|"
            r"need (more|live|current|up-?to-?date) (info|data|information))\b",
            draft,
            flags=re.IGNORECASE,
        ):
            return True
        return False

    @staticmethod
    def _strip_need_web(text: str) -> str:
        """Remove the NEED_WEB token and optional reason line."""
        cleaned = text.replace(NEED_WEB_TOKEN, "").strip()
        return cleaned
