"""Shared OpenAI-compatible client for local Ollama inference."""

from openai import OpenAI

from deep_research.config import settings


def get_openai_client() -> OpenAI:
    """Return an OpenAI SDK client pointed at the local Ollama server."""
    return OpenAI(
        api_key=settings.ollama_api_key,
        base_url=settings.ollama_base_url,
    )


def chat_completion(
    prompt: str,
    *,
    model: str | None = None,
    temperature: float | None = None,
    n: int = 1,
) -> str | list[str]:
    """
    Send a single user message and return the assistant text.

    When ``n > 1``, returns a list of completion strings (used by Tree-of-Thoughts).
    """
    client = get_openai_client()
    response = client.chat.completions.create(
        model=model or settings.chat_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature if temperature is not None else settings.default_temperature,
        n=n,
    )
    contents = [choice.message.content.strip() for choice in response.choices]
    return contents if n > 1 else contents[0]
