"""Application settings loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for models and Ollama endpoints."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_api_key: str = "ollama"
    chat_model: str = "llama3.2:3b"
    reasoning_model: str = "deepseek-r1:8b"
    default_temperature: float = 0.7


settings = Settings()
