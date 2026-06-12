"""ReAct-style deep research agent powered by Groq + LangGraph."""

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from deep_research.agent.search import duckduckgo_search
from deep_research.config import settings

SYSTEM_PROMPT = (
    "You are a deep research assistant. Think step by step, use the web search "
    "tool whenever you need current or factual information, and ground your "
    "claims in what you find. Produce a clear, well-structured final answer."
)


def _make_llm(model: str | None, temperature: float) -> ChatGroq:
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
            "from https://console.groq.com/keys"
        )
    return ChatGroq(
        model=model or settings.reasoning_model,
        temperature=temperature,
        api_key=settings.groq_api_key,
        reasoning_format="hidden",
    )


def build_research_agent(
    *,
    model: str | None = None,
    temperature: float | None = None,
):
    """
    Build a LangGraph ReAct agent with DuckDuckGo search.

    Uses ``create_react_agent`` (current LangGraph standard) instead of the
    deprecated ``initialize_agent`` from legacy LangChain.
    """
    llm = _make_llm(model, temperature if temperature is not None else settings.default_temperature)
    return create_react_agent(
        model=llm,
        tools=[duckduckgo_search],
        prompt=SYSTEM_PROMPT,
    )


def run_research(
    question: str,
    *,
    model: str | None = None,
    temperature: float | None = None,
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
