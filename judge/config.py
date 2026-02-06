"""Configuration loaded from environment variables."""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings sourced from .env or environment variables."""

    google_api_key: str = Field(..., description="Google AI API key")
    gemini_model: str = Field(default="gemini-2.0-flash", description="Gemini model for analysis")
    max_video_frames: int = Field(default=8, description="Max frames to sample from a video")
    api_host: str = Field(default="0.0.0.0", description="API bind host")
    api_port: int = Field(default=8000, description="API bind port")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
