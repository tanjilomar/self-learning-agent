# Self-Learning AI Agent

Python FastAPI service that answers questions with a multi-LLM router (LiteLLM + OpenRouter), recalls past facts from ChromaDB vector memory, and falls back to Tavily web search when the model needs live or incomplete data. Each answered question can be stored so the agent improves over time.

## Project layout

```
.
├── main.py              # FastAPI application entry point
├── agent/
│   ├── __init__.py
│   ├── router.py        # query_llm() with OpenRouter + multi-provider fallback
│   ├── memory.py        # recall_context() / store_memory() via ChromaDB
│   ├── search.py        # web_search() via Tavily
│   └── runner.py        # AgentRunner orchestration workflow
├── requirements.txt
├── .env.example         # Template for API keys
└── README.md
```

## Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai/keys) API key
- A [Tavily](https://tavily.com/) API key (needed when web fallback is enabled)

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example env file and edit it:

```bash
cp .env.example .env
```

Open `.env` and set:

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | Yes | API key from [openrouter.ai/keys](https://openrouter.ai/keys). Used by LiteLLM for chat completions. |
| `TAVILY_API_KEY` | Yes* | API key from [tavily.com](https://tavily.com/). Used when the model needs live/incomplete data. |
| `LLM_MODEL` | No | Default model, e.g. `openrouter/openai/gpt-4o` or `openrouter/google/gemini-2.0-flash`. |

\* `TAVILY_API_KEY` is required for web fallback. You can still call `POST /ask` with `"use_web": false` if you only want memory + LLM.

Example `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
TAVILY_API_KEY=tvly-xxxxxxxx
LLM_MODEL=openrouter/openai/gpt-4o
```

**Do not commit `.env`.** Only `.env.example` belongs in the repository.

### 4. Run the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
# or:
python main.py
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## Core modules

### `query_llm(prompt, model)` — `agent/router.py`

Calls LiteLLM through OpenRouter. Default model is `openrouter/openai/gpt-4o` (or `LLM_MODEL`). On failure, falls back across:

1. OpenAI (`openrouter/openai/gpt-4o`)
2. Gemini (`openrouter/google/gemini-2.0-flash`)
3. Claude (`openrouter/anthropic/claude-3.5-sonnet`)
4. Llama (`openrouter/meta-llama/llama-3.1-70b-instruct`)

### `recall_context` / `store_memory` — `agent/memory.py`

Persistent ChromaDB client. `store_memory(fact_text, source=...)` embeds and saves facts with UTC timestamps. `recall_context(user_query, limit=3)` returns the most similar past facts.

### `web_search(query)` — `agent/search.py`

Queries Tavily when the model signals `[NEED_WEB_SEARCH]` or otherwise needs live data.

### `AgentRunner` — `agent/runner.py`

Workflow:

1. Check ChromaDB memory
2. Query the selected model with memory context
3. If info is incomplete, trigger web search and re-query
4. Save the output into ChromaDB
5. Return the final answer

## API usage

### Health check

```bash
curl http://localhost:8000/api/v1/health
```

### Chat

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is ChromaDB used for?", "model_override": null, "user_id": "demo"}'
```

Response shape:

```json
{
  "response": "...",
  "retrieved_memories": [{"fact": "...", "source": "...", "timestamp": "...", "relevance": 0.9}],
  "model_used": "openrouter/openai/gpt-4o"
}
```

### Learn (force a fact into memory)

```bash
curl -X POST http://localhost:8000/api/v1/learn \
  -H "Content-Type: application/json" \
  -d '{"fact": "The project uses ChromaDB for vector memory.", "category": "architecture"}'
```

Or run the app directly:

```bash
python main.py
```
