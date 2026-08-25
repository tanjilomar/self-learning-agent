# Self-Learning AI Agent

Python FastAPI service that answers questions with a multi-LLM router (LiteLLM + OpenRouter), recalls past answers from ChromaDB vector memory, and falls back to Tavily web search when memory is insufficient. Each answered question can be stored so the agent improves over time.

## Project layout

```
.
├── main.py              # FastAPI application entry point
├── agent/
│   ├── __init__.py
│   ├── router.py        # Multi-LLM handler (LiteLLM / OpenRouter)
│   ├── memory.py        # ChromaDB vector memory
│   └── search.py        # Tavily web search fallback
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
| `TAVILY_API_KEY` | Yes* | API key from [tavily.com](https://tavily.com/). Used when local memory cannot answer confidently. |
| `LLM_MODEL` | No | Default model in LiteLLM format, e.g. `openrouter/openai/gpt-4o-mini`. |

\* `TAVILY_API_KEY` is required for web fallback. You can still call `POST /ask` with `"use_web": false` if you only want memory + LLM.

Example `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
TAVILY_API_KEY=tvly-xxxxxxxx
LLM_MODEL=openrouter/openai/gpt-4o-mini
```

**Do not commit `.env`.** Only `.env.example` belongs in the repository.

### 4. Run the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## API usage

### Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is ChromaDB used for?"}'
```

Optional body fields:

- `model` — override the OpenRouter model for this request
- `use_web` — set `false` to skip Tavily (default `true`)
- `remember` — set `false` to skip writing the Q&A into memory (default `true`)

### Inspect memory

```bash
curl -X POST http://localhost:8000/memory/search \
  -H "Content-Type: application/json" \
  -d '{"query": "ChromaDB", "n_results": 3}'
```

### Health check

```bash
curl http://localhost:8000/health
```

## How learning works

1. The agent embeds and searches past Q&A pairs in ChromaDB.
2. If relevance is low (or memory is empty), it queries Tavily for fresh web context.
3. Context is passed to the selected OpenRouter model via LiteLLM.
4. The new answer is stored in ChromaDB so similar future questions can be answered from memory.

Vector data is persisted under `./chroma_db/` by default.
