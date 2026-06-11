"""ReAct-style deep research agent using LangGraph + Ollama."""

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from deep_research.agent.search import duckduckgo_search
from deep_research.config import settings


def build_research_agent(
    *,
    model: str | None = None,
    temperature: float = 0.2,
    base_url: str | None = None,
):
    """
    Build a LangGraph ReAct agent with DuckDuckGo search.

    Uses ``create_react_agent`` (current LangGraph standard) instead of the
    deprecated ``initialize_agent`` from legacy LangChain.
    """
    ollama_host = (base_url or settings.ollama_base_url).removesuffix("/v1")

    llm = ChatOllama(
        model=model or settings.reasoning_model,
        temperature=temperature,
        base_url=ollama_host,
    )
    return create_react_agent(
        model=llm,
        tools=[duckduckgo_search],
        prompt=(
            "You are a deep research assistant. Think step by step, use web search "
            "when you need current or factual information, and cite what you found. "
            "Give a clear, structured final answer."
        ),
    )


def run_research(
    question: str,
    *,
    model: str | None = None,
    temperature: float = 0.2,
    verbose: bool = False,
) -> str:
    """Run the research agent on a question and return the final answer text."""
    agent = build_research_agent(model=model, temperature=temperature)
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = result["messages"]

    if verbose:
        for message in messages:
            print(f"[{message.type}] {getattr(message, 'content', message)}")

    return messages[-1].content
