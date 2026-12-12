"""Serveur FastAPI principal dispatchant les assistants EMSI et MaintiDoc."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.core.config import settings
from src.core.engines import get_clip_model, get_qdrant_client, get_text_embedder
from src.emsi.router import router as emsi_router
from src.mantidoc.router import router as mantidoc_router

BACKEND_ROOT = Path(__file__).resolve().parents[1]
EMSI_IMAGES_DIR = BACKEND_ROOT / "data" / "emsi" / "extracted_images"
MANTIDOC_IMAGES_DIR = BACKEND_ROOT / "data" / "mantidoc" / "extracted_images"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialisation unique des singletons partagés au démarrage de l'API."""
    EMSI_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MANTIDOC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    get_qdrant_client()
    get_text_embedder()
    get_clip_model()
    yield


app = FastAPI(
    title="AitLahcen Multimodal RAG & Agentic Platform",
    description="API unifiée dispatchant EMSI Multimodal RAG et MaintiDoc SAN Assistant.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Montage des fichiers statiques (schémas et figures extraits par domaine)
app.mount("/images/emsi", StaticFiles(directory=str(EMSI_IMAGES_DIR)), name="emsi_images")
app.mount(
    "/images/mantidoc",
    StaticFiles(directory=str(MANTIDOC_IMAGES_DIR)),
    name="mantidoc_images",
)

# Montage des routeurs isolés
app.include_router(emsi_router)
app.include_router(mantidoc_router)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "emsi_collection": settings.QDRANT_COLLECTION_NAME,
        "mantidoc_collection": settings.MANTIDOC_COLLECTION_NAME,
        "llm_model": settings.LLM_MODEL,
    }
