"""Configuration centralisée chargée exclusivement depuis le fichier .env."""
from __future__ import annotations

from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama & Modèles IA
    OLLAMA_BASE_URL: str = Field(...)
    EMBEDDING_MODEL: str = Field(...)
    LLM_MODEL: str = Field(...)
    CLIP_IMAGE_MODEL: str = Field(...)
    CLIP_TEXT_MODEL: str = Field(...)

    # Qdrant (collections isolées par domaine)
    QDRANT_HOST: str = Field(...)
    QDRANT_PORT: int = Field(...)
    QDRANT_COLLECTION_NAME: str = Field(...)
    MANTIDOC_COLLECTION_NAME: str = Field(default="maintidoc_san_rag")

    # Paramètres RAG
    RAG_K_NEIGHBORS: int = Field(default=8)
    TEXT_SCORE_MIN: float = Field(default=0.20)
    CLIP_IMG2IMG_MIN: float = Field(default=0.52)

    # Serveur MCP Maintenance
    MCP_MAINTENANCE_SCRIPT: str = Field(
        default=str(BACKEND_ROOT.parent / "mcp_maintenance" / "server.py")
    )
    MCP_MAX_CALLS: int = Field(default=3)
    LLM_MAX_CALLS: int = Field(default=6)
    REQUEST_TIMEOUT_SEC: float = Field(default=None)

    REQUEST_TIMEOUT_SEC: float | None = Field(default=None)

    @field_validator("REQUEST_TIMEOUT_SEC", mode="before")
    @classmethod
    def _parse_optional_timeout(cls, v):
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")):
            return None
        return v


    RERANKER_BASE_MODEL: str = Field(default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    RERANKER_OUTPUT_DIR: str = Field(default=str(BACKEND_ROOT / "models" / "maintidoc-reranker-v1"))
    MLFLOW_EXPERIMENT_NAME: str = Field(default="MaintiDoc_Reranker_Finetuning")


settings = Settings()
