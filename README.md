# Deep Research Agent

A clean, production-style **ReAct deep-research agent**: a reasoning LLM (via [Groq](https://groq.com)) that decides when to search the web, reads the results, and returns a grounded, structured answer. It also supports running multiple independent research agents in parallel.

Originally extracted from ByteByteAI AI Engineering Cohort **Project 4 (Section 4 & 5)** and modernized into an installable Python package with a CLI.

> The educational sections of the original notebook (Chain-of-Thought, self-consistency, Tree-of-Thoughts, STaR) were the prerequisite reading that explains *why* this agent works. This repository keeps only the agent itself — the part that ships as a service.

## How It Works

The agent follows the **ReAct** pattern (Reason → Act → Observe), implemented with `langgraph.prebuilt.create_react_agent`:

```mermaid
flowchart LR
    Q[User question] --> A[ReAct agent]
    A --> R[Groq reasoning model]
    R -->|needs facts| S[DuckDuckGo search tool]
    S --> O[Web snippets]
    O --> R
    R --> F[Grounded final answer]
```

1. The model reasons about the question.
2. If it needs current/factual info, it calls the **DuckDuckGo search** tool.
3. Search snippets are fed back as observations.
4. The loop repeats until the model can answer.

## Prerequisites

1. **Python 3.11+**
2. A free **Groq API key** → https://console.groq.com/keys

## Setup

### Option A — uv (recommended)

```bash
cd deepsearch
uv sync
copy .env.example .env   # macOS/Linux: cp .env.example .env
# edit .env and paste your GROQ_API_KEY
```

### Option B — venv + pip

```bash
cd deepsearch
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -e .
copy .env.example .env   # macOS/Linux: cp .env.example .env
# edit .env and paste your GROQ_API_KEY
```

## Configuration

`.env` controls models and the API key:

```env
GROQ_API_KEY=your_groq_api_key_here
REASONING_MODEL=deepseek-r1-distill-llama-70b
FAST_MODEL=llama-3.3-70b-versatile
```

## Usage

### CLI

```bash
# Single deep-research run
deep-research research "What are the best resources to learn machine learning in 2025?"

# Show the full reason -> act -> observe trace
deep-research research "Latest trends in RAG systems?" -v

# Run 3 independent agents in parallel
deep-research parallel "What are the best resources to learn ML in 2025?" --runs 3

# Override the model
deep-research research "Who won the 2024 Nobel Prize in Physics?" --model llama-3.3-70b-versatile
```

(With uv, prefix commands with `uv run`, e.g. `uv run deep-research research "..."`.)

### Python API

```python
from deep_research.agent import run_research, parallel_research

answer = run_research("What are the latest trends in RAG systems?")
print(answer)

answers = parallel_research("Best ML courses in 2025?", n=3)
```

## Project Structure

```
deepsearch/
├── deep_research/
│   ├── config.py                 # Settings + Groq key from .env
│   ├── cli.py                      # CLI entry point
│   └── agent/
│       ├── search.py               # DuckDuckGo search tool (ddgs)
│       ├── research_agent.py       # ReAct agent (Groq + LangGraph)
│       └── parallel_research.py    # Parallel multi-run research
├── pyproject.toml
├── .env.example
└── README.md
```

## Modernization Notes (vs. the original notebook)

| Original notebook | This project |
|-------------------|--------------|
| `langchain.agents.initialize_agent` (deprecated) | `langgraph.prebuilt.create_react_agent` |
| `ChatOllama` (local Ollama) | `ChatGroq` (hosted Groq API) |
| `duckduckgo-search` package | `ddgs` (current metasearch library) |
| Single `.ipynb` with teaching cells | Focused, installable package + CLI |
| Empty `parallel_research` stub | Full `ThreadPoolExecutor` implementation |

## Resume Bullet Points

- Built a **deep-research agent** combining ReAct-style tool use (LangGraph), a hosted reasoning LLM (Groq / DeepSeek-R1 distill), and DuckDuckGo web search to produce grounded, structured answers.
- Designed a **parallel multi-agent runner** that executes independent research passes concurrently for more robust, diverse results.
- Packaged the system as a maintainable Python library with a CLI and environment-based configuration.

**Tech:** Python, Groq API, LangGraph, LangChain, ReAct agents, DuckDuckGo (`ddgs`), pydantic-settings.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `GROQ_API_KEY is not set` | Add your key to `.env` (copied from `.env.example`) |
| Rate limit / 429 errors | Reduce `--runs`, or switch to a smaller Groq model |
| Empty search results | Check your network; `ddgs` aggregates multiple backends |

## License

MIT
