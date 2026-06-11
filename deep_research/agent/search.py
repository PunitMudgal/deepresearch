"""DuckDuckGo web search tool for the research agent."""

from ddgs import DDGS
from langchain_core.tools import tool


def ddg_search(query: str, k: int = 5) -> str:
    """Run a web search and return concatenated snippet text."""
    with DDGS() as ddgs:
        hits = ddgs.text(query, max_results=k)
        snippets = [hit.get("body", "") for hit in hits if hit.get("body")]
    return "\n".join(snippets) if snippets else "No search results found."


@tool
def duckduckgo_search(query: str) -> str:
    """Search the public web. Input: a plain English query. Returns: concatenated snippets."""
    return ddg_search(query)
