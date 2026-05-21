"""
Final Configuration - Updated for Groq + RAG Corrector
"""

from functools import lru_cache
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # ── Core API ─────────────────────────────────────────────────────
    api_key: str = Field(default="dev-secret")
    enable_api_key_auth: bool = True
    enable_request_logging: bool = True
    public_paths: List[str] = Field(default=["/health", "/ready", "/docs", "/openapi.json", "/metrics"])

    # ── CORS ─────────────────────────────────────────────────────────
    cors_origins: List[str] = Field(default=["*"])

    # ── Groq ─────────────────────────────────────────────────────────
    groq_api_key: str = Field(default="")
    groq_model: str = "llama-3.1-8b-instant"

    # ── Ollama (Legacy) ──────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1-rag"
    ollama_timeout: int = 180
    ollama_keep_alive: str = "10m"

    # ── Qdrant Cloud ─────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "rag-corrector"

    # ── Embeddings ───────────────────────────────────────────────────
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 8
    embedding_max_length: int = 512

    # ── Reranker ─────────────────────────────────────────────────────
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"
    reranker_batch_size: int = 16

    # ── File Upload ──────────────────────────────────────────────────
    max_file_size_mb: int = 50

    # ── Hallucination & Refinement ───────────────────────────────────
    hallucination_max_context_chars: int = 12000

    # ── Generation ───────────────────────────────────────────────────
    generation_temperature: float = 0.1
    answer_max_tokens: int = 1024

    # ── Refiner / Corrector ──────────────────────────────────────────
    refiner_max_tokens: int = 1024
    refiner_temperature: float = 0.1

    # ── PostgreSQL ───────────────────────────────────────────────────
    enable_postgres: bool = False
    database_url: str = "postgresql+asyncpg://rag:rag-password@localhost:5432/rag-corrector"

    # ── Pipeline ─────────────────────────────────────────────────────
    relevance_threshold: float = 0.60
    confidence_threshold: float = 0.85
    hyde_trigger_threshold: float = 0.55
    max_refinement_iterations: int = 3
    top_k_retrieval: int = 20
    top_k_rerank: int = 5

    # ── Chunking ─────────────────────────────────────────────────────
    parent_chunk_size: int = 1024
    child_chunk_size: int = 256
    chunk_overlap: int = 32

    # ── App ──────────────────────────────────────────────────────────
    log_level: str = "INFO"
    environment: str = "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()