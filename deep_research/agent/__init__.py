"""Deep research agent: ReAct loop with web search."""

from deep_research.agent.parallel_research import parallel_research
from deep_research.agent.research_agent import run_research

__all__ = ["run_research", "parallel_research"]
