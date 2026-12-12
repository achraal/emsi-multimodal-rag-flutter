"""Schémas Pydantic stricts pour les entrées, sorties et actions MaintiDoc."""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Référence documentaire vérifiable liée à un extrait ou schéma récupéré."""
    document_id: str = Field(..., description="Identifiant du document (ex: SAN-MAN-001)")
    page: int = Field(..., ge=1, description="Numéro de page exacte dans le document")
    element_id: str = Field(..., description="Identifiant de l'élément (ex: P05-TAB01, FIG-04)")


class ProposedTicketAction(BaseModel):
    """Brouillon de ticket de maintenance soumis à validation humaine avant création MCP."""
    action_type: Literal["create_ticket"] = "create_ticket"
    equipment_id: str = Field(..., description="Identifiant de l'équipement (ex: SAN-LAB-2000)")
    title: str = Field(..., min_length=5, max_length=150)
    description: str = Field(..., min_length=10)
    evidence_ids: list[str] = Field(default_factory=list)
    approval_required: bool = True
    idempotency_key: str = Field(..., description="Clé unique SHA-256 pour éviter les doublons")


class MaintiDocResponse(BaseModel):
    """Contrat de sortie structuré obligatoire pour toute réponse de l'assistant."""
    status: Literal["answered", "needs_clarification", "access_denied", "out_of_scope"]
    answer: str = Field(..., description="Réponse documentaire factuelle en français")
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: Optional[str] = Field(
        default=None,
        description="Question posée au technicien si l'image ou le contexte est ambigu",
    )
    proposed_action: Optional[ProposedTicketAction] = Field(
        default=None,
        description="Brouillon de ticket préparé (jamais exécuté sans approbation humaine)",
    )
    execution_meta: dict[str, str | int | float] = Field(
        default_factory=dict,
        description="Versions du modèle, du prompt, du reranker et métriques d'exécution",
    )


class VisualAnalysisResult(BaseModel):
    """Sortie structurée de l'étape d'analyse visuelle initiale d'une photo."""
    equipment_detected: Optional[str] = None
    indicator_color: Optional[Literal["vert", "orange", "rouge", "inconnu"]] = None
    alarm_code_visible: Optional[str] = None
    is_readable: bool = True
    visual_observations: list[str] = Field(default_factory=list)
    clip_search_query_en: str = Field(
        ...,
        description="Requête visuelle en anglais optimisée pour CLIP ViT-B-32",
    )


class MaintiDocAskRequest(BaseModel):
    """Requête API entrante vers /mantidoc/ask."""
    question: str = Field(..., min_length=2, max_length=2000)
    image_base64: Optional[str] = None
    equipment_id: Optional[str] = "SAN-LAB-2000"
    user_groups: list[str] = Field(default_factory=lambda: ["tech_san"])
    request_ticket: bool = False


class TicketApprovalRequest(BaseModel):
    """Requête d'approbation explicite d'un brouillon de ticket par le technicien."""
    thread_id: str
    approved: bool
    modified_title: Optional[str] = None
    modified_description: Optional[str] = None
