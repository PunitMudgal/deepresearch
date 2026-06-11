"""Sequential revision: draft, critique, and iteratively improve an answer."""

from openai import OpenAI

from deep_research.config import settings
from deep_research.llm_client import get_openai_client


def sequential_revision(
    question: str,
    *,
    max_steps: int = 3,
    model: str | None = None,
    temperature: float = 0.7,
    verbose: bool = True,
    client: OpenAI | None = None,
) -> str:
    """
    Produce an initial answer, then ask the model to revise it for clarity and accuracy.

    Each revision round conditions on the previous draft, accumulating improvements
    without drifting from the original question.
    """
    client = client or get_openai_client()
    model = model or settings.chat_model

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Keep your answers clear and correct.",
        },
        {"role": "user", "content": question},
    ]
    draft = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    ).choices[0].message.content.strip()

    if verbose:
        print(f"Draft 1: {draft}")

    for idx in range(1, max_steps):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Improve answers by making them "
                    "clearer and more accurate."
                ),
            },
            {"role": "user", "content": question},
            {"role": "assistant", "content": draft},
            {
                "role": "user",
                "content": (
                    "Please revise your answer. Make it clearer, more accurate, and "
                    "better written. Only include the new answer."
                ),
            },
        ]
        draft = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        ).choices[0].message.content.strip()
        if verbose:
            print(f"Draft {idx + 1}: {draft}")

    return draft
