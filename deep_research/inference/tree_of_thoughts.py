"""Tree-of-Thoughts: beam search over reasoning branches."""

import re
from collections.abc import Iterable

from deep_research.config import settings
from deep_research.llm_client import chat_completion


def _neighbors(word: str, vocabulary: set[str]) -> Iterable[str]:
    """Yield one-letter-edit neighbors that exist in the vocabulary."""
    for i, c1 in enumerate(word):
        for c2 in "abcdefghijklmnopqrstuvwxyz":
            if c1 != c2:
                candidate = word[:i] + c2 + word[i + 1 :]
                if candidate in vocabulary:
                    yield candidate


def word_ladder_tree_of_thought(
    start: str,
    goal: str,
    vocabulary: set[str],
    *,
    max_depth: int = 5,
    beam_width: int = 4,
) -> list[str] | None:
    """
    Solve a word-ladder puzzle with beam search (classic ToT without an LLM).

    Each thought is a candidate word; paths are scored by edit distance to the goal.
    """
    frontier: list[list[str]] = [[start]]
    for _ in range(max_depth):
        candidates: list[list[str]] = []
        for path in frontier:
            for nxt in _neighbors(path[-1], vocabulary):
                if nxt in path:
                    continue
                candidates.append(path + [nxt])

        if not candidates:
            break

        scored = sorted(
            candidates,
            key=lambda path: sum(a != b for a, b in zip(path[-1], goal, strict=False)),
        )
        frontier = scored[:beam_width]
        if any(path[-1] == goal for path in frontier):
            return next(path for path in frontier if path[-1] == goal)

    return None


def _propose_thoughts(question: str, state: str, *, k: int, model: str) -> list[str]:
    prompt = f"""You are exploring solutions.
Problem: {question}
Current partial solution: {state or "(empty)"}

Propose at most {k} different next thoughts."""
    return chat_completion(prompt, model=model, temperature=0.9, n=k)


def _score_state(question: str, state: str, *, model: str) -> int:
    prompt = f"""Problem: {question}
Rate from 1-10 how promising this partial solution is:
{state}

Reply with a single integer score."""
    text = chat_completion(prompt, model=model, temperature=0.0)
    try:
        return int(re.findall(r"\d+", text)[0])
    except (IndexError, ValueError):
        return 5


def generic_tree_of_thoughts(
    question: str,
    *,
    depth: int = 2,
    width: int = 2,
    model: str | None = None,
) -> tuple[str, int]:
    """
    LLM-based Tree-of-Thoughts with fixed depth and beam width.

    At each level the model proposes ``width`` thoughts, scores each partial
    solution, and keeps only the top ``width`` branches.
    """
    model = model or settings.chat_model
    frontier: list[tuple[str, int]] = [("", 0)]

    for _ in range(depth):
        new_frontier: list[tuple[str, int]] = []
        for state, _ in frontier:
            for thought in _propose_thoughts(question, state, k=width, model=model):
                new_state = f"{state}\n{thought}".strip()
                score = _score_state(question, new_state, model=model)
                new_frontier.append((new_state, score))

        new_frontier.sort(key=lambda item: item[1], reverse=True)
        frontier = new_frontier[:width]

    best_state, best_score = frontier[0]
    return best_state, best_score
