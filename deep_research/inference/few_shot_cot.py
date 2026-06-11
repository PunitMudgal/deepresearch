"""Few-shot Chain-of-Thought prompting via demonstration examples."""

from deep_research.config import settings
from deep_research.llm_client import chat_completion

DEFAULT_EXAMPLES = """Q: If it is 3 PM in London (UTC+0), what time is it in New York (UTC-5)?
A: London is 5 hours ahead, so we subtract 5. The final answer is 10 AM.

Q: A tank holds 60 L of water. It leaks 3 L per hour and is filled at 5 L per hour. How much water after 4 h?
A: Net fill = 5-3 = 2 L/h. 2x4 = 8 L. The final answer is 68 L.
"""


def few_shot_cot(
    question: str,
    *,
    examples: str = DEFAULT_EXAMPLES,
    model: str | None = None,
    temperature: float = 0.9,
) -> str:
    """
    Answer a question by showing the model a few worked reasoning examples first.

    The model learns the Q/A + step-by-step format from demonstrations, then
    applies the same pattern to the new question.
    """
    prompt = f"{examples}Q: {question}\nA:"
    return chat_completion(
        prompt,
        model=model or settings.chat_model,
        temperature=temperature,
    )
