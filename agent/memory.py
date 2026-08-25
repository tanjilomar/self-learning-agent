"""
ChromaDB-backed vector memory for the self-learning agent.

Persistent client stores newly learned facts with timestamps so the agent can
``recall_context`` on later queries.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import chromadb
from chromadb.config import Settings

# Module-level persistent client / collection (initialized on first use).
_client: chromadb.PersistentClient | None = None
_collection: Any = None

DEFAULT_PERSIST_DIRECTORY = "./chroma_db"
DEFAULT_COLLECTION_NAME = "agent_memory"


def _get_collection(
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """Lazily initialize a persistent ChromaDB client and collection."""
    global _client, _collection
    if _collection is not None:
        return _collection

    _client = chromadb.PersistentClient(
        path=persist_directory,
        settings=Settings(anonymized_telemetry=False),
    )
    # Default embedding function generates vectors when documents are added/queried.
    _collection = _client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


def init_memory(
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Explicitly initialize (or re-initialize) the persistent ChromaDB client."""
    global _client, _collection
    _client = None
    _collection = None
    _get_collection(persist_directory, collection_name)


def store_memory(
    fact_text: str,
    source: str = "user_input",
    category: str | None = None,
) -> str:
    """
    Generate embeddings and store a newly learned fact in ChromaDB.

    Args:
        fact_text: Free-form fact / Q&A text to remember.
        source: Provenance tag (e.g. ``user_input``, ``web_search``, ``agent_output``).
        category: Optional category label for the fact.

    Returns:
        The document ID assigned to this memory entry.
    """
    collection = _get_collection()
    doc_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    meta: dict[str, Any] = {
        "source": source,
        "timestamp": timestamp,
    }
    if category:
        meta["category"] = category

    collection.add(
        ids=[doc_id],
        documents=[fact_text],
        metadatas=[meta],
    )
    return doc_id


def recall_context(user_query: str, limit: int = 3) -> list[dict[str, Any]]:
    """
    Search ChromaDB and return relevant past facts for ``user_query``.

    Each result contains ``fact``, ``source``, ``timestamp``, and ``relevance``.
    """
    collection = _get_collection()
    if collection.count() == 0:
        return []

    raw = collection.query(
        query_texts=[user_query],
        n_results=min(limit, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict[str, Any]] = []
    for doc, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        # Cosine distance → relevance score (1 = identical).
        relevance = max(0.0, 1.0 - float(distance))
        item: dict[str, Any] = {
            "fact": doc,
            "source": meta.get("source", "unknown"),
            "timestamp": meta.get("timestamp", ""),
            "relevance": relevance,
        }
        if meta.get("category"):
            item["category"] = meta["category"]
        results.append(item)
    return results


def format_memory_context(memories: list[dict[str, Any]]) -> str:
    """Turn recalled facts into a prompt-ready context block."""
    if not memories:
        return ""
    lines = ["Relevant facts from memory:"]
    for i, mem in enumerate(memories, start=1):
        lines.append(
            f"{i}. [{mem.get('source', 'unknown')}] {mem['fact']} "
            f"(relevance={mem.get('relevance', 0):.2f})"
        )
    return "\n".join(lines)
