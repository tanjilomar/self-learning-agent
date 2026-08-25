"""
Tavily web search fallback.

Used when local vector memory does not contain enough relevant context to
answer the user's question confidently.
"""

from __future__ import annotations

import os
from typing import Any

from tavily import TavilyClient


class WebSearch:
    """Thin wrapper around the Tavily Search API."""

    def __init__(self, api_key: str | None = None) -> None:
        # Prefer an explicit key; otherwise read TAVILY_API_KEY from the environment.
        key = api_key or os.getenv("TAVILY_API_KEY")
        if not key:
            raise ValueError(
                "TAVILY_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self._client = TavilyClient(api_key=key)

    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """
        Run a web search and return a normalized list of results.

        Each result has: title, url, content, score.
        """
        response = self._client.search(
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

    def format_context(self, results: list[dict[str, Any]]) -> str:
        """Turn search hits into a prompt-ready context block."""
        if not results:
            return ""
        lines = ["Web search results:"]
        for i, hit in enumerate(results, start=1):
            lines.append(
                f"{i}. {hit['title']} ({hit['url']})\n   {hit['content']}"
            )
        return "\n".join(lines)
