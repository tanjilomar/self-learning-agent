"""
Tavily web search fallback.

``web_search`` is used when models report low confidence or need live data.
"""

from __future__ import annotations

import os
from typing import Any

from tavily import TavilyClient

_client: TavilyClient | None = None


def _get_client(api_key: str | None = None) -> TavilyClient:
    """Lazily create a Tavily client from TAVILY_API_KEY."""
    global _client
    if _client is not None and api_key is None:
        return _client

    key = api_key or os.getenv("TAVILY_API_KEY")
    if not key:
        raise ValueError(
            "TAVILY_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    _client = TavilyClient(api_key=key)
    return _client


def web_search(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """
    Query the Tavily API for live web results.

    Returns a list of dicts with ``title``, ``url``, ``content``, and ``score``.
    """
    client = _get_client()
    response = client.search(
        query=query,
        max_results=max_results,
        include_answer=False,
    )

    results: list[dict[str, Any]] = []
    for item in response.get("results", []):
        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
                "score": item.get("score", 0.0),
            }
        )
    return results


def format_search_context(results: list[dict[str, Any]]) -> str:
    """Turn Tavily hits into a prompt-ready context block."""
    if not results:
        return ""
    lines = ["Live web search results:"]
    for i, hit in enumerate(results, start=1):
        lines.append(
            f"{i}. {hit['title']} ({hit['url']})\n   {hit['content']}"
        )
    return "\n".join(lines)
