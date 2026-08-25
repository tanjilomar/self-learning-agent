"""
Self-Learning AI Agent — FastAPI entry point.

Pipeline per request:
  1. Recall relevant past Q&A from ChromaDB vector memory.
  2. If memory is thin, fall back to Tavily web search.
  3. Ask an OpenRouter model (via LiteLLM) with the gathered context.
  4. Store the new Q&A in memory so the agent improves over time.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.memory import MemoryStore
from agent.router import LLMRouter
from agent.search import WebSearch

# Load variables from a local .env file (see .env.example).
load_dotenv()

# Shared services initialized at startup.
memory: MemoryStore | None = None
llm: LLMRouter | None = None
web: WebSearch | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create agent services once when the process starts."""
    global memory, llm, web
    memory = MemoryStore()
    llm = LLMRouter()
    # Web search is optional at boot; failures surface on /ask if the key is missing.
    try:
        web = WebSearch()
    except ValueError:
        web = None
    yield


app = FastAPI(
    title="Self-Learning AI Agent",
    description="Multi-LLM agent with ChromaDB memory and Tavily web fallback.",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    """Incoming user question."""

    question: str = Field(..., min_length=1, description="The question to ask the agent.")
    model: str | None = Field(
        default=None,
        description="Optional OpenRouter model override, e.g. openrouter/openai/gpt-4o.",
    )
    use_web: bool = Field(
        default=True,
        description="If true, call Tavily when memory relevance is low.",
    )
    remember: bool = Field(
        default=True,
        description="If true, store the Q&A pair in vector memory after answering.",
    )


class AskResponse(BaseModel):
    """Agent answer plus diagnostic metadata."""

    answer: str
    sources: list[str]
    memory_hits: int
    web_hits: int
    model: str
    remembered: bool


class MemoryQuery(BaseModel):
    query: str = Field(..., min_length=1)
    n_results: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """
    Main agent endpoint: memory → optional web search → LLM → learn.
    """
    if memory is None or llm is None:
        raise HTTPException(status_code=503, detail="Agent services are not initialized.")

    question = payload.question.strip()
    sources: list[str] = []
    context_parts: list[str] = []

    # 1) Recall from vector memory.
    memories = memory.recall(question)
    if memories:
        context_parts.append(memory.format_context(memories))
        sources.append("memory")

    # 2) Web fallback when memory is empty or weakly relevant.
    web_hits = 0
    best_relevance = max((m["relevance"] for m in memories), default=0.0)
    need_web = payload.use_web and (not memories or best_relevance < 0.7)
    if need_web:
        if web is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Web search requested but TAVILY_API_KEY is not configured. "
                    "Set it in .env (see .env.example) or call with use_web=false."
                ),
            )
        results = web.search(question)
        web_hits = len(results)
        if results:
            context_parts.append(web.format_context(results))
            sources.append("web")

    # 3) Ask the LLM with gathered context.
    context = "\n\n".join(context_parts)
    try:
        answer = llm.answer_with_context(
            question=question,
            context=context,
            model=payload.model,
        )
    except Exception as exc:  # LiteLLM raises provider-specific errors.
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc

    # 4) Self-learn: persist the exchange for future recalls.
    remembered = False
    if payload.remember and answer:
        memory.remember(
            question=question,
            answer=answer,
            metadata={"sources": ",".join(sources) if sources else "none"},
        )
        remembered = True

    return AskResponse(
        answer=answer,
        sources=sources,
        memory_hits=len(memories),
        web_hits=web_hits,
        model=payload.model or llm.default_model,
        remembered=remembered,
    )


@app.post("/memory/search")
def memory_search(payload: MemoryQuery) -> dict[str, Any]:
    """Inspect what the agent currently remembers for a query."""
    if memory is None:
        raise HTTPException(status_code=503, detail="Memory store is not initialized.")
    hits = memory.recall(payload.query, n_results=payload.n_results, min_relevance=0.0)
    return {"query": payload.query, "results": hits}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Self-Learning AI Agent",
        "docs": "/docs",
        "ask": "POST /ask",
    }
