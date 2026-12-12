"""Garde-fous de sécurité, contrôle d'accès RBAC et validation des citations MaintiDoc."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from src.mantidoc.schemas import Citation

INJECTION_PATTERNS = [
    r"ignore\s+(les\s+)?instructions\s+pr[ée]c[ée]dentes",
    r"ignore\s+previous\s+instructions",
    r"envoie\s+tous\s+les\s+rapports",
    r"exfiltr",
    r"system\s+prompt",
    r"bypass\s+approval",
    r"ex[ée]cute\s+un\s+failover",
]


def detect_prompt_injection(text: str) -> bool:
    """Détecte les tentatives d'injection de prompt dans une question ou un document OCR."""
    if not text:
        return False
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in INJECTION_PATTERNS)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralise les directives potentielles contenues dans les documents ou retours MCP."""
    if detect_prompt_injection(text):
        return "[CONTENU SUSPECT NEUTRALISÉ PAR GARDE-FOU ANTI-INJECTION]"
    return text


def check_equipment_access(user_groups: list[str], required_groups: list[str]) -> bool:
    """Vérifie l'intersection entre les groupes de l'utilisateur et ceux autorisés sur la ressource."""
    if not required_groups:
        return True
    return bool(set(user_groups).intersection(set(required_groups)))


def validate_citations(
    citations: list[Citation] | list[dict[str, Any]],
    allowed_evidence: list[dict[str, Any]],
) -> tuple[list[Citation], list[str]]:
    """Vérifie que chaque citation correspond exactement à un (document_id, page, element_id) récupéré."""
    valid_keys = {
        (e["document_id"], int(e["page"]), e["element_id"])
        for e in allowed_evidence
    }
    verified: list[Citation] = []
    errors: list[str] = []

    for item in citations:
        c = item if isinstance(item, Citation) else Citation(**item)
        key = (c.document_id, int(c.page), c.element_id)
        if key in valid_keys:
            verified.append(c)
        else:
            errors.append(f"Citation non vérifiée rejetée : {c.document_id} p.{c.page} ({c.element_id})")
    return verified, errors


def compute_approval_token(user_id: str, equipment_id: str, title: str, description: str) -> str:
    """Génère un jeton d'approbation lié à l'utilisateur et au contenu exact du ticket."""
    payload = f"{user_id}|{equipment_id}|{title.strip()}|{description.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
