"""Recherche hybride (texte + visuel) filtrée RBAC, fusion RRF et reranking MaintiDoc."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sentence_transformers import CrossEncoder

from src.core.config import settings
from src.core.engines import get_clip_model, get_qdrant_client, get_text_embedder
from src.mantidoc.guardrails import sanitize_untrusted_text

COLLECTION_NAME = getattr(settings, "MANTIDOC_COLLECTION_NAME", "maintidoc_san_rag")
FINETUNED_RERANKER_DIR = Path(__file__).resolve().parents[2] / "models" / "maintidoc-reranker-v1"
BASE_RERANKER_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

_reranker_instance: CrossEncoder | None = None


def get_reranker() -> tuple[CrossEncoder, str]:
    """Charge le reranker fine-tuné local s'il existe, sinon le modèle multilingue de base."""
    global _reranker_instance
    if FINETUNED_RERANKER_DIR.exists():
        version = "maintidoc-reranker-v1 (fine-tuned)"
        model_path = str(FINETUNED_RERANKER_DIR)
    else:
        version = f"{BASE_RERANKER_NAME} (base)"
        model_path = BASE_RERANKER_NAME

    if _reranker_instance is None:
        _reranker_instance = CrossEncoder(model_path, device="cpu")
    return _reranker_instance, version


def _build_rbac_filter(user_groups: list[str], equipment_family: str | None = None) -> Filter:
    """Filtre Qdrant obligatoire avant récupération (contrôle d'accès documentaire)."""
    must_conditions = [
        FieldCondition(key="access_groups", match=MatchAny(any=user_groups)),
    ]
    if equipment_family:
        must_conditions.append(
            FieldCondition(key="equipment_family", match=MatchAny(any=[equipment_family]))
        )
    return Filter(must=must_conditions)


def fuse_rrf(text_hits: list[dict], visual_hits: list[dict], k: int = 60) -> list[dict]:
    """Fusion Reciprocal Rank Fusion par page (reprise de apps.py)."""
    totals: dict[int, float] = {}
    contributors: dict[int, list[str]] = {}
    for source, hits in [("texte", text_hits), ("visuel", visual_hits)]:
        pages_seen = set()
        for rank, h in enumerate(hits, 1):
            page = int(h["page"])
            if page in pages_seen:
                continue
            pages_seen.add(page)
            totals[page] = totals.get(page, 0.0) + 1.0 / (k + rank)
            contributors.setdefault(page, []).append(source)
    return [
        {"page": p, "rrf_score": round(score, 5), "sources": sorted(set(contributors[p]))}
        for p, score in sorted(totals.items(), key=lambda x: -x[1])
    ]


def hybrid_search_and_rerank(
    question: str,
    user_groups: list[str],
    clip_query_en: str | None = None,
    image_base64: str | None = None,
    equipment_family: str | None = "SAN-LAB-2000",
    top_pages: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Exécute la recherche multimodale RBAC, la fusion RRF et le reranking Cross-Encoder."""
    client = get_qdrant_client()
    text_embedder = get_text_embedder()
    clip_model = get_clip_model()
    rbac_filter = _build_rbac_filter(user_groups, equipment_family)

    # 1. Recherche vectorielle textuelle (BGE-M3)
    q_vec = text_embedder.encode(question, normalize_embeddings=True).tolist()
    text_res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        using="text",
        query_filter=rbac_filter,
        limit=10,
        with_payload=True,
    ).points
    text_hits = [pt.payload for pt in text_res if pt.payload]

    # 2. Recherche vectorielle visuelle (CLIP texte->image ou image->image)
    visual_hits: list[dict] = []
    if image_base64:
        raw_img = base64.b64decode(image_base64)
        pil_img = Image.open(io.BytesIO(raw_img)).convert("RGB")
        v_vec = clip_model.encode(pil_img, normalize_embeddings=True).tolist()
    elif clip_query_en:
        v_vec = clip_model.encode(clip_query_en, normalize_embeddings=True).tolist()
    else:
        v_vec = None

    if v_vec is not None:
        vis_res = client.query_points(
            collection_name=COLLECTION_NAME,
            query=v_vec,
            using="image",
            query_filter=rbac_filter,
            limit=6,
            with_payload=True,
        ).points
        visual_hits = [pt.payload for pt in vis_res if pt.payload]

    # 3. Fusion RRF par page
    merged_pages = fuse_rrf(text_hits, visual_hits)[:top_pages]
    selected_page_nums = {p["page"] for p in merged_pages}

    # 4. Collecte des candidats textuels/tableaux sur les pages retenues et Reranking
    candidates = [
        h for h in text_hits
        if int(h["page"]) in selected_page_nums and h.get("element_type") in ("texte", "tableau")
    ]
    # Déduplication par element_id
    unique_candidates = list({c["element_id"]: c for c in candidates}.values())

    reranker, reranker_version = get_reranker()
    if unique_candidates:
        pairs = [(question, c["content"][:1500]) for c in unique_candidates]
        scores = reranker.predict(pairs)
        for cand, sc in zip(unique_candidates, scores):
            cand["rerank_score"] = float(sc)
        unique_candidates.sort(key=lambda x: -x["rerank_score"])

    # 5. Construction des preuves nettoyées + images associées aux pages retenues
    evidence: list[dict[str, Any]] = []
    for item in unique_candidates[:5]:
        evidence.append({
            "document_id": item["document_id"],
            "page": int(item["page"]),
            "element_id": item["element_id"],
            "element_type": item["element_type"],
            "content": sanitize_untrusted_text(item["content"][:2500]),
        })

    chosen_images = [
        v for v in visual_hits if int(v["page"]) in selected_page_nums
    ][:2]
    for img in chosen_images:
        evidence.append({
            "document_id": img["document_id"],
            "page": int(img["page"]),
            "element_id": img["element_id"],
            "element_type": "image",
            "content": img["content"],
            "image_path": img.get("image_path"),
            "image_url": img.get("image_url"),
        })

    return evidence, chosen_images, reranker_version
