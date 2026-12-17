"""Application settings, loaded from environment variables and `.env`.

All runtime configuration lives here so that nothing reads `os.environ` directly.
The generator LLM and the judge LLM are configured independently: the judge
must never silently fall back to the generator's settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["anthropic"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # SEC EDGAR
    sec_user_agent: str = "FilingsQA your.name@example.com"
    sec_max_requests_per_second: int = Field(default=10, ge=1, le=10)

    # Generator LLM (system under test)
    llm_provider: LLMProvider = "anthropic"
    llm_model: str = "claude-haiku-5-5"
    # No temperature: current Claude models reject non-default sampling params (ADR-013).
    llm_effort: Effort = "low"
    llm_max_tokens: int = Field(default=4096, ge=256)
    anthropic_api_key: SecretStr | None = None
    # Explicit, so a host-level ANTHROPIC_BASE_URL (e.g. set by a dev tool) cannot silently
    # redirect the bot's traffic. Read from ANTHROPIC_API_BASE_URL only.
    anthropic_api_base_url: str = "https://api.anthropic.com"

    # Judge LLM (evaluation only)
    judge_provider: LLMProvider = "anthropic"
    judge_model: str = "claude-sonnet-5-5"
    judge_effort: Effort = "medium"

    # LLM cache
    llm_cache_enabled: bool = True
    llm_cache_dir: Path = Path(".cache/llm")

    # Vector store
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "filings"

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"

    # Retrieval
    retrieval_top_k: int = Field(default=16, ge=1, le=50)  # chosen from the k sweep, ADR-028
    # Comparisons: "split" gives each company ceil(k/n) chunks, "each" gives every company k.
    retrieval_multi_ticker: Literal["split", "each"] = "each"  # ADR-029
    # Soft period boost: an extra ranked list restricted to the fiscal year / form the question
    # mentions, fused with RRF. Nothing is filtered out (ADR-029).
    retrieval_period_boost: bool = True
    # Optional cross-encoder re-ranking of the top hybrid candidates (ADR-033). None = off.
    reranker_model: str | None = None
    rerank_candidates: int = Field(default=50, ge=1, le=200)
    # "replace": cross-encoder order is final; "fuse": RRF of hybrid and cross-encoder (ADR-034).
    rerank_mode: Literal["replace", "fuse"] = "replace"
    retrieval_prefetch_k: int = Field(default=40, ge=1, le=200)

    @field_validator("sec_user_agent")
    @classmethod
    def _user_agent_has_contact(cls, value: str) -> str:
        # SEC blocks anonymous clients; the User-Agent must contain a contact email.
        if "@" not in value:
            raise ValueError("SEC_USER_AGENT must contain a contact email address")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
