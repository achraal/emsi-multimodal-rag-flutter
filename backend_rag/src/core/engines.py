"""Singletons partagés (Qdrant, BGE-M3, CLIP) pour optimiser l'empreinte RAM."""
from __future__ import annotations

from functools import lru_cache
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.core.config import settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Retourne l'instance unique du client Qdrant."""
    return QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)


@lru_cache(maxsize=1)
def get_text_embedder() -> SentenceTransformer:
    """Charge BGE-M3 sur CPU une seule fois pour les deux domaines."""
    model_id = (
        "BAAI/bge-m3"
        if settings.EMBEDDING_MODEL == "bge-m3"
        else settings.EMBEDDING_MODEL
    )
    return SentenceTransformer(model_id, device="cpu")


@lru_cache(maxsize=1)
def get_clip_model() -> SentenceTransformer:
    """Charge CLIP ViT-B-32 sur CPU une seule fois."""
    name = settings.CLIP_IMAGE_MODEL
    if not name.startswith("sentence-transformers/"):
        name = f"sentence-transformers/{name}"
    return SentenceTransformer(name, device="cpu")
