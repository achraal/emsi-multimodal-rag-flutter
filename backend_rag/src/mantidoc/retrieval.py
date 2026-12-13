"""Recherche hybride (texte + visuel) filtrée RBAC, fusion RRF et reranking MaintiDoc."""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any

from PIL import Image
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sentence_transformers import CrossEncoder

from src.core.config import BACKEND_ROOT, settings
from src.core.engines import get_clip_model, get_qdrant_client, get_text_embedder
from src.mantidoc.guardrails import sanitize_untrusted_text

EXACT_CODE_RE = re.compile(
    r"\b(?:AL-\d+|DIAG-[A-Z0-9-]+|DISC-\d+|PROC-[A-Z0-9-]+|FIG-\d+|INC-\d+|ALARM-TAB-\d+)\b",
    re.I,
)
VISUAL_INTENT_RE = re.compile(
    r"\b(?:voyant|led|photo|image|sch[eé]ma|figure|panneau|visuel)\b",
    re.I,
)

_reranker_instance: CrossEncoder | None = None


def _resolve_reranker_dir() -> Path:
    out = Path(settings.RERANKER_OUTPUT_DIR)
    return out if out.is_absolute() else (BACKEND_ROOT / out)


def get_reranker() -> tuple[CrossEncoder, str]:
    """Charge le reranker fine-tuné local s'il existe, sinon le modèle multilingue de base."""
    global _reranker_instance
    finetuned_dir = _resolve_reranker_dir()
    base_name = settings.RERANKER_BASE_MODEL

    if finetuned_dir.exists():
        version = f"{finetuned_dir.name} (fine-tuned)"
        model_path = str(finetuned_dir)
    else:
        version = f"{base_name} (base)"
        model_path = base_name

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
    """Fusion Reciprocal Rank Fusion par page."""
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
    top_pages: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Recherche hybride (BGE-M3 + boost lexical exact + CLIP conditionnel) + RRF + Reranker."""
    client = get_qdrant_client()
    text_embedder = get_text_embedder()
    clip_model = get_clip_model()
    rbac_filter = _build_rbac_filter(user_groups, equipment_family)
    collection_name = settings.MANTIDOC_COLLECTION_NAME

    # 1. Recherche vectorielle textuelle élargie (toutes les pages + tableaux du manuel)
    q_vec = text_embedder.encode(question, normalize_embeddings=True).tolist()
    text_res = client.query_points(
        collection_name=collection_name,
        query=q_vec,
        using="text",
        query_filter=rbac_filter,
        limit=20,
        with_payload=True,
    ).points

    # Boost de rang si la requête contient un code exact présent dans le chunk (ex: AL-01)
    exact_codes = [c.upper() for c in EXACT_CODE_RE.findall(question)]
    scored_text_hits: list[tuple[float, dict]] = []
    for pt in text_res:
        if not pt.payload:
            continue
        content_upper = pt.payload.get("content", "").upper()
        exact_matches = sum(1 for code in exact_codes if code in content_upper)
        combined_score = float(pt.score or 0.0) + (0.35 * exact_matches)
        scored_text_hits.append((combined_score, pt.payload))

    scored_text_hits.sort(key=lambda x: -x[0])
    text_hits = [payload for _, payload in scored_text_hits]

    # 2. Recherche visuelle CLIP uniquement si image jointe ou intention visuelle explicite
    visual_hits: list[dict] = []
    use_visual = bool(image_base64) or bool(VISUAL_INTENT_RE.search(question))
    v_vec = None
    if image_base64:
        raw_img = base64.b64decode(image_base64)
        pil_img = Image.open(io.BytesIO(raw_img)).convert("RGB")
        v_vec = clip_model.encode(pil_img, normalize_embeddings=True).tolist()
    elif use_visual and clip_query_en:
        v_vec = clip_model.encode(clip_query_en, normalize_embeddings=True).tolist()

    if v_vec is not None:
        vis_res = client.query_points(
            collection_name=collection_name,
            query=v_vec,
            using="image",
            query_filter=rbac_filter,
            limit=6,
            with_payload=True,
        ).points
        visual_hits = [pt.payload for pt in vis_res if pt.payload]

    # 3. Fusion RRF par page (top_pages=4 pour couvrir texte + tableau + figure)
    merged_pages = fuse_rrf(text_hits, visual_hits)[:top_pages]
    selected_page_nums = {p["page"] for p in merged_pages}

    # 4. Collecte des candidats sur les pages retenues et Reranking
    candidates = [
        h for h in text_hits
        if int(h["page"]) in selected_page_nums and h.get("element_type") in ("texte", "tableau")
    ]
    unique_candidates = list({c["element_id"]: c for c in candidates}.values())

    reranker, reranker_version = get_reranker()
    if unique_candidates:
        pairs = [(question, c["content"][:1500]) for c in unique_candidates]
        scores = reranker.predict(pairs)
        for cand, sc in zip(unique_candidates, scores):
            content_upper = cand.get("content", "").upper()
            bonus = 2.0 * sum(1 for code in exact_codes if code in content_upper)
            cand["rerank_score"] = float(sc) + bonus
        unique_candidates.sort(key=lambda x: -x["rerank_score"])

    # 5. Construction des preuves (top 6 éléments pour inclure texte + tableau de la page)
    evidence: list[dict[str, Any]] = []
    for item in unique_candidates[:6]:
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
