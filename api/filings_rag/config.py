from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5436/filings"
    cors_origins: str = "http://localhost:3005"
    corpus_dir: Path = _REPO / "data" / "filings"
    eval_file: Path = _REPO / "eval" / "questions.jsonl"
    seed_on_start: bool = True  # ingest the demo corpus when the database is empty
    hnsw_ef_search: int = Field(default=80, ge=10, le=1000)
    max_upload_mb: int = Field(default=25, ge=1, le=200)

    # hashing (default, keyless) or openai (any OpenAI-compatible /embeddings endpoint)
    embedder: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-004"
    # extractive (default, keyless, cannot hallucinate) or openai (any OpenAI-compatible /chat/completions endpoint)
    answer_writer: Literal["extractive", "openai"] = "extractive"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.0-flash"

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
