"""Run multiple independent research agents in parallel for diverse answers."""

from concurrent.futures import ThreadPoolExecutor, as_completed

from deep_research.agent.research_agent import run_research


def parallel_research(
    query: str,
    *,
    n: int = 3,
    model: str | None = None,
) -> list[str]:
    """
    Launch ``n`` independent research runs and collect answers in submission order.

    Useful for multi-agent-style setups where diverse reasoning paths are merged
    or compared downstream (e.g., voting, synthesis).
    """
    answers: list[str | None] = [None] * n

    with ThreadPoolExecutor(max_workers=n) as executor:
        futures = {
            executor.submit(run_research, query, model=model): idx
            for idx in range(n)
        }
        for future in as_completed(futures):
            idx = futures[future]
            answers[idx] = future.result()

    return [answer or "" for answer in answers]
