"""
Application configuration.

Centralizes all environment-driven settings using pydantic-settings so that
every other module reads configuration from a single, validated source of
truth instead of scattering `os.getenv` calls throughout the codebase.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly typed application settings, loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- General ---
    app_name: str = "Enterprise Knowledge AI"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = True

    # --- Paths ---
    data_dir: Path = Path("data")
    upload_dir: Path = Path("data/uploads")
    index_dir: Path = Path("data/index")
    cache_dir: Path = Path("data/cache")
    log_dir: Path = Path("data/logs")
    eval_report_dir: Path = Path("data/eval_reports")

    # --- Chunking ---
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 100

    # --- Embeddings ---
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    embedding_dimension: int = 384

    # --- Retrieval ---
    default_top_k: int = 5
    max_top_k: int = 20
    min_similarity_score: float = 0.25

    # --- Confidence layer ---
    confidence_similarity_weight: float = 0.6
    confidence_support_weight: float = 0.25
    confidence_consistency_weight: float = 0.15
    confidence_reject_threshold: float = 0.35
    min_supporting_chunks: int = 1
    confidence_min_top_similarity: float = 0.30

    # --- LLM provider ---
    llm_provider: Literal["openai", "anthropic", "groq", "huggingface", "mock"] = "mock"
    llm_model_name: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 800
    llm_timeout_seconds: int = 60

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    huggingface_api_key: str | None = None

    # --- API / server ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    max_upload_mb: int = 50
    cors_allow_origins: str = "*"

    # --- Logging ---
    log_level: str = "INFO"

    def ensure_directories(self) -> None:
        """Create all runtime directories if they do not already exist."""
        for directory in (
            self.data_dir,
            self.upload_dir,
            self.index_dir,
            self.cache_dir,
            self.log_dir,
            self.eval_report_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
