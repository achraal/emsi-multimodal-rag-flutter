"""Ingestion multimodale (texte, tableaux, schémas) vers Qdrant pour MaintiDoc."""
from __future__ import annotations

import hashlib
import io
import uuid
from pathlib import Path

import pymupdf
from PIL import Image
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.core.config import settings
from src.core.engines import get_clip_model, get_qdrant_client, get_text_embedder

COLLECTION_NAME = getattr(settings, "MANTIDOC_COLLECTION_NAME", "maintidoc_san_rag")
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "mantidoc"
MANUALS_DIR = DATA_DIR / "manuals"
IMAGES_DIR = DATA_DIR / "extracted_images"


def ensure_collection() -> None:
    """Crée la collection Qdrant avec vecteurs nommés (text: 1024d, image: 512d) si absente."""
    client = get_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "text": VectorParams(size=1024, distance=Distance.COSINE),
                "image": VectorParams(size=512, distance=Distance.COSINE),
            },
        )


def parse_manual_pdf(
    pdf_path: Path,
    document_id: str = "SAN-MAN-001",
    revision: str = "1.1",
    equipment_family: str = "SAN-LAB-2000",
    access_groups: list[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Extrait les blocs texte, tableaux structurés et figures d'un manuel PDF."""
    access_groups = access_groups or ["tech_san", "admin_maintenance"]
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    raw_bytes = pdf_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()[:12]

    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    text_records: list[dict] = []
    image_records: list[dict] = []

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        base_meta = {
            "document_id": document_id,
            "revision": revision,
            "source_file": pdf_path.name,
            "sha": sha,
            "page": page_num,
            "equipment_family": equipment_family,
            "access_groups": access_groups,
        }

        # 1. Extraction texte trié
        txt = page.get_text("text", sort=True).strip()
        if txt:
            text_records.append({
                **base_meta,
                "element_id": f"P{page_num:02d}-TEXT",
                "element_type": "texte",
                "content": txt,
            })

        # 2. Extraction des tableaux (reprise de apps.py)
        try:
            found_tables = page.find_tables()
            for t_idx, table in enumerate(found_tables.tables, 1):
                rows = table.extract()
                clean = [[str(v or "").strip() for v in row] for row in rows if any(row)]
                if not clean:
                    continue
                table_md = "\n".join(" | ".join(r) for r in clean)
                text_records.append({
                    **base_meta,
                    "element_id": f"P{page_num:02d}-TAB{t_idx:02d}",
                    "element_type": "tableau",
                    "content": table_md,
                })
        except Exception:
            pass

        # 3. Extraction des schémas / images intégrées
        seen_xrefs = set()
        for img_idx, info in enumerate(page.get_images(full=True), 1):
            xref = info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                extracted = doc.extract_image(xref)
                im = Image.open(io.BytesIO(extracted["image"])).convert("RGB")
                if im.width < 120 or im.height < 85:
                    continue
                element_id = f"P{page_num:02d}-IMG{img_idx:02d}"
                img_filename = f"{document_id}_{element_id}.png"
                img_filepath = IMAGES_DIR / img_filename
                im.save(img_filepath, format="PNG")
                image_records.append({
                    **base_meta,
                    "element_id": element_id,
                    "element_type": "image",
                    "image_path": str(img_filepath),
                    "image_url": f"/images/mantidoc/{img_filename}",
                    "width": im.width,
                    "height": im.height,
                    "content": f"Schéma technique {element_id} (page {page_num}, {im.width}x{im.height}px)",
                })
            except Exception:
                continue

    doc.close()
    return text_records, image_records


def ingest_mantidoc_corpus() -> int:
    """Indexe tous les manuels du dossier data/mantidoc/manuals dans Qdrant."""
    ensure_collection()
    client = get_qdrant_client()
    text_embedder = get_text_embedder()
    clip_model = get_clip_model()

    points: list[PointStruct] = []
    for pdf_file in sorted(MANUALS_DIR.glob("*.pdf")):
        text_items, image_items = parse_manual_pdf(pdf_file)

        for item in text_items:
            vec = text_embedder.encode(item["content"], normalize_embeddings=True).tolist()
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"text": vec},
                    payload=item,
                )
            )

        for img_item in image_items:
            pil_img = Image.open(img_item["image_path"]).convert("RGB")
            img_vec = clip_model.encode(pil_img, normalize_embeddings=True).tolist()
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"image": img_vec},
                    payload=img_item,
                )
            )

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


if __name__ == "__main__":
    total = ingest_mantidoc_corpus()
    print(f"[MaintiDoc] {total} éléments indexés dans '{COLLECTION_NAME}'.")
