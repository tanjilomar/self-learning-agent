"""
Self-Learning AI Agent — FastAPI application entry point.

Endpoints under ``/api/v1``:
  - POST /chat  — AgentRunner (memory → LLM → optional web → store)
  - POST /learn — Force a fact into ChromaDB via ``store_memory``
  - GET  /health — Liveness probe
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.memory import store_memory
from agent.runner import AgentRunner

# Load variables from a local .env file (see .env.example).
load_dotenv()

runner: AgentRunner | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create the shared AgentRunner once when the process starts."""
    global runner
    runner = AgentRunner()
    yield


app = FastAPI(
    title="Self-Learning AI Agent",
    description="Multi-LLM agent with ChromaDB memory and Tavily web fallback.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow browser clients / local frontends to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Chat turn sent to the self-learning agent."""

    query: str = Field(..., min_length=1, description="User question or prompt.")
    model_override: str | None = Field(
        default=None,
        description=(
            "Optional OpenRouter model id, e.g. openrouter/openai/gpt-4o "
            "or openrouter/google/gemini-2.0-flash."
        ),
    )
    user_id: str | None = Field(
        default=None,
        description="Optional caller id used when tagging stored memories.",
    )


class ChatResponse(BaseModel):
    """Structured chat result returned to the client."""

    response: str
    retrieved_memories: list[dict[str, Any]]
    model_used: str


class LearnRequest(BaseModel):
    """Explicit fact to inject into vector memory."""

    fact: str = Field(..., min_length=1, description="Fact text to store in ChromaDB.")
    category: str | None = Field(
        default=None,
        description="Optional category label for the fact.",
    )


class LearnResponse(BaseModel):
    status: str
    memory_id: str
    category: str | None = None


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    """Basic health check returning server status."""
    return {"status": "ok", "service": "self-learning-ai-agent"}


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """
    Accept a ChatRequest, run AgentRunner, store generated facts, and return
    the answer plus retrieved memories and the model that produced it.
    """
    if runner is None:
        raise HTTPException(status_code=503, detail="AgentRunner is not initialized.")

    try:
        result = runner.run(
            payload.query,
            model=payload.model_override,
            user_id=payload.user_id,
            remember=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return ChatResponse(
        response=result["response"],
        retrieved_memories=result.get("retrieved_memories", []),
        model_used=result["model_used"],
    )


@app.post("/api/v1/learn", response_model=LearnResponse)
def learn(payload: LearnRequest) -> LearnResponse:
    """Directly force a fact into ChromaDB vector memory via ``store_memory``."""
    try:
        memory_id = store_memory(
            payload.fact.strip(),
            source="user_input",
            category=payload.category,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to store memory: {exc}") from exc

    return LearnResponse(
        status="stored",
        memory_id=memory_id,
        category=payload.category,
    )


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Self-Learning AI Agent",
        "docs": "/docs",
        "health": "GET /api/v1/health",
        "chat": "POST /api/v1/chat",
        "learn": "POST /api/v1/learn",
    }


# ---------------------------------------------------------------------------
# Uvicorn launcher
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
