"""
ChromaDB-backed vector memory for the self-learning agent.

Stores past Q&A pairs so the agent can retrieve relevant context on future
queries instead of always hitting the LLM or the web.
"""

from __future__ import annotations

import uuid
from typing import Any

import chromadb
from chromadb.config import Settings


class MemoryStore:
    """Persistent vector memory using a local ChromaDB collection."""

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "agent_memory",
    ) -> None:
        # Persist to disk so the agent "remembers" across restarts.
        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def remember(self, question: str, answer: str, metadata: dict[str, Any] | None = None) -> str:
        """
        Store a question/answer pair for future retrieval.

        Returns the document ID assigned to this memory.
        """
        doc_id = str(uuid.uuid4())
        meta = {"question": question, **(metadata or {})}
        # ChromaDB embeds documents with its default embedding function.
        self._collection.add(
            ids=[doc_id],
            documents=[f"Q: {question}\nA: {answer}"],
            metadatas=[meta],
        )
        return doc_id

    def recall(self, query: str, n_results: int = 3, min_relevance: float = 0.5) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant memories for a query.

        ChromaDB returns cosine *distances* (lower = more similar). We convert
        them to a 0–1 relevance score and filter below ``min_relevance``.
        """
        if self._collection.count() == 0:
            return []

        raw = self._collection.query(
            query_texts=[query],
            n_results=min(n_results, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        results: list[dict[str, Any]] = []
        documents = raw.get("documents") or [[]]
        metadatas = raw.get("metadatas") or [[]]
        distances = raw.get("distances") or [[]]

        for doc, meta, distance in zip(documents[0], metadatas[0], distances[0]):
            # Cosine distance → relevance (1 = identical, 0 = orthogonal).
            relevance = max(0.0, 1.0 - float(distance))
            if relevance < min_relevance:
                continue
            results.append(
                {
                    "document": doc,
                    "metadata": meta or {},
                    "relevance": relevance,
                }
            )
        return results

    def format_context(self, memories: list[dict[str, Any]]) -> str:
        """Turn recalled memories into a prompt-ready context block."""
        if not memories:
            return ""
        lines = ["Relevant knowledge from memory:"]
        for i, mem in enumerate(memories, start=1):
            lines.append(f"{i}. {mem['document']}")
        return "\n".join(lines)
