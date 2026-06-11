"""Self-consistency: sample multiple reasoning paths and majority-vote the answer."""

import collections
import re

from deep_research.config import settings
from deep_research.llm_client import chat_completion


def _cot_answer(
    question: str,
    *,
    model: str | None = None,
    temperature: float = 1.3,
) -> tuple[str, str | None]:
    """Run one CoT sample and extract the substring after 'Therefore,'."""
    prompt = f"""Answer the following question with step-by-step reasoning and final answer after **Therefore,**.
Question: {question}
Let's think step by step."""
    content = chat_completion(
        prompt,
        model=model or settings.chat_model,
        temperature=temperature,
    )
    match = re.search(r"[Tt]herefore,?\s*(.*)", content, re.DOTALL)
    extracted = match.group(1).strip() if match else None
    return content, extracted


def self_consistent_answer(
    question: str,
    *,
    n: int = 5,
    model: str | None = None,
    temperature: float = 0.9,
) -> tuple[str | None, collections.Counter[str | None]]:
    """
    Sample ``n`` independent CoT answers and return the majority vote.

    Returns the winning answer and a Counter of all extracted final answers.
    """
    answers: list[str | None] = []
    for _ in range(n):
        _, answer = _cot_answer(question, model=model, temperature=temperature)
        answers.append(answer)

    counter: collections.Counter[str | None] = collections.Counter(answers)
    winner, _ = counter.most_common(1)[0]
    return winner, counter
