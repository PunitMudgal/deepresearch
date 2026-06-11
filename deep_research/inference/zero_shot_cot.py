"""Zero-shot Chain-of-Thought via the 'Let's think step by step' cue."""

from deep_research.config import settings
from deep_research.llm_client import chat_completion


def zero_shot_cot(
    question: str,
    *,
    role: str = "You are a knowledgeable tutor. Answer the question.",
    model: str | None = None,
    temperature: float = 0.0,
) -> str:
    """
    Elicit step-by-step reasoning without providing any examples.

    Adding a short CoT cue activates latent reasoning in instruction-tuned models.
    """
    prompt = f"""{role}
Question: {question}
Let's think step by step."""
    return chat_completion(
        prompt,
        model=model or settings.chat_model,
        temperature=temperature,
    )
