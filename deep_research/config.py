"""Application settings loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Groq-powered research agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq API key — get one free at https://console.groq.com/keys
    groq_api_key: str = ""

    # Reasoning model used by the deep-research agent.
    reasoning_model: str = "deepseek-r1-distill-llama-70b"

    # Faster general model used for parallel runs / lighter tasks.
    fast_model: str = "llama-3.3-70b-versatile"

    default_temperature: float = 0.2

    # Max web-search snippets fed back to the model per query.
    search_results: int = 5


settings = Settings()
