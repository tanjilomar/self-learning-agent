"""
Self-Learning AI Agent — FastAPI entry point.

Delegates each question to ``AgentRunner``:
  Memory (ChromaDB) → LLM (LiteLLM/OpenRouter w/ fallback) → Web (Tavily) → Store.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.memory import recall_context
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
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    """Incoming user question."""

    question: str = Field(..., min_length=1, description="The question to ask the agent.")
    model: str | None = Field(
        default=None,
        description=(
            "Optional OpenRouter model override, e.g. openrouter/openai/gpt-4o "
            "or openrouter/google/gemini-2.0-flash."
        ),
    )
    use_web: bool = Field(
        default=True,
        description="If true, allow Tavily when the model needs live/incomplete data.",
    )
    remember: bool = Field(
        default=True,
        description="If true, store the final answer into ChromaDB memory.",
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
    """Main agent endpoint — runs the full AgentRunner workflow."""
    if runner is None:
        raise HTTPException(status_code=503, detail="AgentRunner is not initialized.")

    try:
        result = runner.run(
            payload.question,
            model=payload.model,
            use_web=payload.use_web,
            remember=payload.remember,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return AskResponse(**result)


@app.post("/memory/search")
def memory_search(payload: MemoryQuery) -> dict[str, Any]:
    """Inspect what the agent currently remembers for a query."""
    hits = recall_context(payload.query, limit=payload.n_results)
    return {"query": payload.query, "results": hits}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Self-Learning AI Agent",
        "docs": "/docs",
        "ask": "POST /ask",
    }
