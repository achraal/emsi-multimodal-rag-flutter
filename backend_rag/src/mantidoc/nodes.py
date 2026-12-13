"""Nœuds d'exécution du workflow agentique LangGraph pour MaintiDoc."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypedDict

import yaml
from ollama import Client

from src.core.config import settings
from src.mantidoc.guardrails import (
    check_equipment_access,
    detect_prompt_injection,
    validate_citations,
)
from src.mantidoc.mcp_client import MaintenanceMCPClient
from src.mantidoc.retrieval import hybrid_search_and_rerank
from src.mantidoc.schemas import (
    MaintiDocResponse,
    ProposedTicketAction,
    VisualAnalysisResult,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt(filename: str) -> tuple[str, str]:
    data = yaml.safe_load((PROMPTS_DIR / filename).read_text(encoding="utf-8"))
    return data["system_prompt"], data["version"]


class AgentState(TypedDict, total=False):
    user_id: str
    user_groups: list[str]
    question: str
    image_base64: str | None
    equipment_id: str
    request_ticket: bool
    llm_calls: int
    visual_analysis: dict[str, Any]
    evidence: list[dict[str, Any]]
    reranker_version: str
    mcp_history: str
    final_response: dict[str, Any]
    ticket_approved: bool


def _parse_json_response(raw: str) -> dict:
    """Nettoie les éventuels blocs ```json ... ``` et parse l'objet JSON."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("La sortie du modèle n'est pas un objet JSON valide.")
    return obj


def _chat_ollama_json(
    system_prompt: str,
    user_content: str,
    images_b64: list[str] | None = None,
) -> dict:
    msg: dict[str, Any] = {"role": "user", "content": user_content}
    if images_b64:
        msg["images"] = images_b64
    client = Client(
        host=settings.OLLAMA_BASE_URL,
        timeout=settings.REQUEST_TIMEOUT_SEC,
    )
    resp = client.chat(
        model=settings.LLM_MODEL,
        messages=[{"role": "system", "content": system_prompt}, msg],
        think=False,
        format="json",
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 1400},
    )
    return _parse_json_response(resp.message.content)


def node_verify_access(state: AgentState) -> AgentState:
    """Étape 1 : Contrôle d'accès RBAC et détection d'injection dans la requête."""
    if detect_prompt_injection(state["question"]):
        resp = MaintiDocResponse(
            status="out_of_scope",
            answer="Requête bloquée par le contrôle de sécurité (tentative d'injection détectée).",
            uncertainties=["Entrée rejetée avant consultation documentaire."],
        )
        return {"final_response": resp.model_dump()}

    if not check_equipment_access(state.get("user_groups", []), ["tech_san", "admin_maintenance"]):
        resp = MaintiDocResponse(
            status="access_denied",
            answer="Accès refusé : vos habilitations ne permettent pas de consulter le corpus SAN-LAB 2000.",
        )
        return {"final_response": resp.model_dump()}

    return {"llm_calls": 0}


def node_analyze_visual(state: AgentState) -> AgentState:
    """Étape 2 : Analyse de la photographie fournie par le technicien (si présente)."""
    if not state.get("image_base64"):
        return {
            "visual_analysis": VisualAnalysisResult(
                clip_search_query_en="SAN storage array controllers fibre channel diagram"
            ).model_dump()
        }

    if state.get("llm_calls", 0) >= settings.LLM_MAX_CALLS:
        raise RuntimeError(f"Budget maximum de {settings.LLM_MAX_CALLS} appels modèle dépassé.")

    sys_prompt, _ = _load_prompt("visual_analysis_v1.yaml")
    raw_json = _chat_ollama_json(
        sys_prompt,
        f"Analyse cette photographie liée à la question : {state['question']}",
        images_b64=[state["image_base64"]],
    )
    parsed = VisualAnalysisResult(**raw_json)
    return {
        "visual_analysis": parsed.model_dump(),
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def node_retrieve_evidence(state: AgentState) -> AgentState:
    """Étape 3 : Recherche multimodale Qdrant (RBAC) + RRF + Reranker fine-tuné."""
    vis = state.get("visual_analysis", {})
    evidence, _, reranker_ver = hybrid_search_and_rerank(
        question=state["question"],
        user_groups=state["user_groups"],
        clip_query_en=vis.get("clip_search_query_en"),
        image_base64=state.get("image_base64"),
        equipment_family=state.get("equipment_id", "SAN-LAB-2000"),
    )
    return {"evidence": evidence, "reranker_version": reranker_ver}


async def node_consult_mcp(state: AgentState) -> AgentState:
    """Étape 4 : Consultation de l'historique et des tickets ouverts via MCP."""
    mcp = MaintenanceMCPClient(max_calls=settings.MCP_MAX_CALLS)
    eq_id = state.get("equipment_id", "SAN-LAB-2000")
    groups = state.get("user_groups", [])
    try:
        hist = await mcp.get_equipment_history(eq_id, groups)
        open_t = await mcp.get_open_tickets(eq_id, groups)
        return {"mcp_history": f"Historique interventions :\n{hist}\n\nTickets ouverts :\n{open_t}"}
    except Exception as exc:
        return {"mcp_history": f"Service MCP indisponible ({type(exc).__name__})."}


def node_generate_and_verify(state: AgentState) -> AgentState:
    """Étape 5 : Génération de la réponse JSON, vérification des citations et brouillon de ticket."""
    llm_calls = state.get("llm_calls", 0)
    if llm_calls >= settings.LLM_MAX_CALLS:
        raise RuntimeError(f"Budget maximum de {settings.LLM_MAX_CALLS} appels modèle dépassé.")

    evidence = state.get("evidence", [])
    if not evidence:
        resp = MaintiDocResponse(
            status="needs_clarification",
            answer="Aucune preuve documentaire autorisée n'a été trouvée pour cette demande.",
            uncertainties=["Corpus vide ou permissions insuffisantes."],
            clarification_question="Pouvez-vous préciser le modèle d'équipement et le code d'alarme ?",
        )
        return {"final_response": resp.model_dump()}

    sys_prompt, prompt_ver = _load_prompt("answer_v1.yaml")
    allowed_ids = [
        {"document_id": e["document_id"], "page": e["page"], "element_id": e["element_id"]}
        for e in evidence
    ]
    evidence_block = "\n\n".join(
        f"[{e['document_id']} | p.{e['page']} | {e['element_id']} | {e['element_type']}]\n{e['content']}"
        for e in evidence
    )

    user_prompt = (
        f"Question du technicien : {state['question']}\n"
        f"Analyse visuelle : {json.dumps(state.get('visual_analysis', {}), ensure_ascii=False)}\n"
        f"Contexte MCP :\n{state.get('mcp_history', 'Aucun')}\n\n"
        f"PREUVES DOCUMENTAIRES :\n{evidence_block}\n\n"
        f"IDs AUTORISÉS : {json.dumps(allowed_ids, ensure_ascii=False)}"
    )

    raw_answer = _chat_ollama_json(sys_prompt, user_prompt)
    llm_calls += 1

    verified_citations, citation_errors = validate_citations(
        raw_answer.get("citations", []), evidence
    )
    uncertainties = list(raw_answer.get("uncertainties", [])) + citation_errors

    proposed_action = None
    if state.get("request_ticket") and raw_answer.get("status") == "answered":
        if llm_calls >= settings.LLM_MAX_CALLS:
            raise RuntimeError(f"Budget maximum de {settings.LLM_MAX_CALLS} appels modèle dépassé.")
        t_prompt, _ = _load_prompt("ticket_draft_v1.yaml")
        draft_raw = _chat_ollama_json(
            t_prompt,
            f"Équipement : {state.get('equipment_id', 'SAN-LAB-2000')}\n"
            f"Diagnostic : {raw_answer.get('answer')}\n"
            f"Historique MCP : {state.get('mcp_history', '')}",
        )
        llm_calls += 1
        idem_seed = f"{state.get('user_id')}|{draft_raw['equipment_id']}|{draft_raw['title']}"
        proposed_action = ProposedTicketAction(
            equipment_id=draft_raw["equipment_id"],
            title=draft_raw["title"],
            description=draft_raw["description"],
            evidence_ids=[c.element_id for c in verified_citations],
            idempotency_key=hashlib.sha256(idem_seed.encode()).hexdigest()[:24],
        )

    final_resp = MaintiDocResponse(
        status=raw_answer.get("status", "needs_clarification"),
        answer=raw_answer.get("answer", ""),
        citations=verified_citations,
        uncertainties=uncertainties,
        clarification_question=raw_answer.get("clarification_question"),
        proposed_action=proposed_action,
        execution_meta={
            "llm_model": settings.LLM_MODEL,
            "prompt_version": prompt_ver,
            "reranker_version": state.get("reranker_version", "unknown"),
        },
    )
    return {
        "final_response": final_resp.model_dump(),
        "llm_calls": llm_calls,
    }
