# Deep Research System

A production-style Python project that implements **inference-time reasoning techniques** and a **ReAct deep-research agent** with live web search. Originally built as ByteByteAI AI Engineering Cohort **Project 4**, refactored into a modular package suitable for portfolios and resumes.

## What This Project Does

| Module | Technique | Purpose |
|--------|-----------|---------|
| `inference/few_shot_cot.py` | Few-shot Chain-of-Thought | Teach reasoning format via examples |
| `inference/zero_shot_cot.py` | Zero-shot CoT | Elicit steps with "Let's think step by step" |
| `inference/self_consistency.py` | Self-consistency | Sample multiple paths, majority-vote answer |
| `inference/sequential_revision.py` | Sequential revision | Draft → critique → improve iteratively |
| `inference/tree_of_thoughts.py` | Tree-of-Thoughts | Beam search over reasoning branches |
| `training/star.py` | STaR (reference) | Document rationale bootstrapping for fine-tuning |
| `agent/research_agent.py` | ReAct + tools | Reasoning model + DuckDuckGo web search |
| `agent/parallel_research.py` | Multi-run research | Parallel agent runs for diverse answers |

## Architecture

```mermaid
flowchart TB
    subgraph inference [Inference-Time Scaling]
        FS[Few-shot CoT]
        ZS[Zero-shot CoT]
        SC[Self-Consistency]
        SR[Sequential Revision]
        TOT[Tree-of-Thoughts]
    end

    subgraph agent [Deep Research Agent]
        Q[User Question]
        LLM[ChatOllama - deepseek-r1]
        REACT[LangGraph ReAct Loop]
        DDG[DuckDuckGo Search]
        A[Structured Answer]
    end

    Q --> REACT
    REACT --> LLM
    LLM -->|tool call| DDG
    DDG -->|observations| REACT
    REACT --> A
```

## Prerequisites

1. **Python 3.11+**
2. **[Ollama](https://ollama.com)** running locally
3. Pulled models:

```bash
ollama pull llama3.2:3b
ollama pull deepseek-r1:8b
```

> `llama3.2:3b` powers inference-time demos. `deepseek-r1:8b` powers the deep-research agent.

## Setup (choose one)

### Option A — uv (recommended)

[uv](https://docs.astral.sh/uv/) is fast and handles virtualenvs automatically.

```bash
# Install uv (if needed)
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

cd deepsearch
uv sync
cp .env.example .env   # Windows: copy .env.example .env
```

Run commands inside the uv environment:

```bash
uv run deep-research few-shot "A rectangle has perimeter 40 cm and width 5 cm. What is its length?"
uv run deep-research research "What are the best resources to learn machine learning in 2025?"
```

### Option B — standard venv + pip

```bash
cd deepsearch
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -e .
cp .env.example .env   # Windows: copy .env.example .env
```

### Optional: GPT-2 comparison demo

```bash
uv sync --extra gpt2
uv run python examples/optional_gpt2_cot.py
```

## Configuration

Copy `.env.example` to `.env` and adjust if needed:

```env
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama
CHAT_MODEL=llama3.2:3b
REASONING_MODEL=deepseek-r1:8b
```

## CLI Usage

```bash
# Few-shot Chain-of-Thought
deep-research few-shot "Your question here"

# Zero-shot CoT
deep-research zero-shot "Why do we use neural networks to build LLMs?"

# Self-consistency (5 samples, majority vote)
deep-research self-consistency "What is the square root of 144?"

# Sequential revision (3 drafts)
deep-research revision "If a rectangle is twice as long as it is wide and perimeter is 30 cm, what is the area?"

# Word-ladder ToT (no LLM, pure search)
deep-research word-ladder hit cog

# LLM Tree-of-Thoughts
deep-research tot "Design a weekend science workshop for 12-year-olds"

# Deep research agent (web search + reasoning)
deep-research research "What are the best resources to learn ML in 2025?"

# Parallel multi-agent-style runs
deep-research parallel "What are the best resources to learn ML in 2025?" --runs 3
```

## Project Structure

```
deepsearch/
├── deep_research/
│   ├── config.py              # Settings from .env
│   ├── llm_client.py          # Ollama via OpenAI-compatible API
│   ├── cli.py                 # CLI entry point
│   ├── inference/             # Inference-time scaling methods
│   ├── training/              # STaR reference loop
│   └── agent/                 # ReAct research agent + parallel runs
├── examples/
│   └── optional_gpt2_cot.py    # GPT-2 vs chat-model comparison
├── pyproject.toml
├── .env.example
└── README.md
```

## Python API Examples

```python
from deep_research.inference import few_shot_cot, zero_shot_cot, self_consistent_answer
from deep_research.agent import run_research, parallel_research

# Few-shot CoT
print(few_shot_cot("A rectangle has perimeter 40 cm and width 5 cm. What is its length?"))

# Self-consistency
winner, votes = self_consistent_answer("What is the square root of 144?", n=5)

# Deep research
answer = run_research("What are the latest trends in RAG systems?")
print(answer)

# Parallel research
answers = parallel_research("Best ML courses in 2025?", n=3)
```

## Key Design Decisions (vs. original notebook)

| Notebook | This project |
|----------|--------------|
| `langchain.agents.initialize_agent` (deprecated) | `langgraph.prebuilt.create_react_agent` |
| `langchain_community.ChatOllama` | `langchain_ollama.ChatOllama` |
| `duckduckgo-search` package | `ddgs` (current metasearch library) |
| Single `.ipynb` cells | Modular package with CLI |
| Incomplete `parallel_research` stub | Full `ThreadPoolExecutor` implementation |

## Resume Bullet Points

Use these (customize with your name/metrics):

- Built a **deep-research agent** combining ReAct-style tool use (LangGraph), local reasoning LLMs (Ollama/deepseek-r1), and DuckDuckGo web search for grounded answers.
- Implemented **inference-time scaling** methods: few-shot/zero-shot CoT, self-consistency voting, sequential revision, and Tree-of-Thoughts beam search.
- Structured a cohort notebook into a **maintainable Python package** with CLI, env-based config, and modular inference/agent layers.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Connection refused` to Ollama | Run `ollama serve` and verify `http://localhost:11434` |
| Empty agent responses | Update `langchain-ollama`; ensure model supports tool calling |
| Slow research agent | Use a smaller reasoning model or reduce parallel `--runs` |
| Search returns nothing | Check network; `ddgs` queries multiple backends |

## License

MIT
