"""Routes FastAPI dédiées à l'assistant MaintiDoc (/mantidoc/*)."""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.core.config import settings
from src.mantidoc.graph import maintidoc_app_graph
from src.mantidoc.guardrails import (
    check_equipment_access,
    compute_approval_token,
    detect_prompt_injection,
    validate_citations,
)
from src.mantidoc.ingestion import ingest_mantidoc_corpus
from src.mantidoc.mcp_client import MaintenanceMCPClient
from src.mantidoc.nodes import node_analyze_visual
from src.mantidoc.retrieval import hybrid_search_and_rerank
from src.mantidoc.schemas import MaintiDocAskRequest, TicketApprovalRequest

router = APIRouter(prefix="/mantidoc", tags=["MaintiDoc Assistant"])

stream_llm = ChatOllama(
    model=settings.LLM_MODEL,
    base_url=settings.OLLAMA_BASE_URL,
    num_ctx=8192,
    num_predict=1024,
    temperature=0.1,
    reasoning=False,
)


def _sse_event(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/ask-stream")
async def ask_maintidoc_stream(payload: MaintiDocAskRequest) -> StreamingResponse:
    """Exécute le pipeline MaintiDoc en streaming SSE tout en conservant le state LangGraph pour HITL."""
    thread_id = str(uuid.uuid4())
    user_id = "tech_demo_01"
    equipment_id = payload.equipment_id or "SAN-LAB-2000"

    async def event_generator():
        # 1. Sécurité & RBAC immédiats (alignés sur node_verify_access)
        if detect_prompt_injection(payload.question):
            yield _sse_event("final", {
                "thread_id": thread_id,
                "status": "out_of_scope",
                "answer": "Requête bloquée par le contrôle de sécurité (tentative d'injection détectée).\nEntrée rejetée avant consultation documentaire.",
                "citations": [],
                "uncertainties": ["Entrée rejetée avant consultation documentaire."],
            })
            return

        if not check_equipment_access(payload.user_groups, ["tech_san", "admin_maintenance"]):
            yield _sse_event("final", {
                "thread_id": thread_id,
                "status": "access_denied",
                "answer": f"Accès refusé : vos habilitations ne permettent pas de consulter le corpus {equipment_id}.",
                "citations": [],
                "uncertainties": [],
            })
            return

        # 2. Analyse visuelle (si image jointe) via node_analyze_visual
        vis_analysis: dict[str, Any] = {}
        if payload.image_base64:
            yield _sse_event("status", {"step": "Analyse visuelle de l'image..."})
            vis_state = await asyncio.to_thread(
                node_analyze_visual,
                {
                    "question": payload.question,
                    "image_base64": payload.image_base64,
                },
            )
            vis_analysis = vis_state.get("visual_analysis", {})

        # 3. Recherche hybride Qdrant (alignée sur node_retrieve_evidence)
        yield _sse_event("status", {"step": "Recherche documentaire & reranking..."})
        evidences, _, _ = await asyncio.to_thread(
            hybrid_search_and_rerank,
            question=payload.question,
            user_groups=payload.user_groups,
            clip_query_en=vis_analysis.get("clip_search_query_en"),
            image_base64=payload.image_base64,
            equipment_family=equipment_id,
        )

        # 4. Consultation MCP (alignée sur node_consult_mcp)
        yield _sse_event("status", {"step": "Consultation de l'historique MCP..."})
        mcp = MaintenanceMCPClient(max_calls=settings.MCP_MAX_CALLS)
        try:
            history_res = await mcp.get_equipment_history(equipment_id, payload.user_groups)
            tickets_res = await mcp.get_open_tickets(equipment_id, payload.user_groups)
            mcp_context = f"Historique interventions :\n{history_res}\n\nTickets ouverts :\n{tickets_res}"
        except Exception as exc:
            mcp_context = f"Service MCP indisponible ({type(exc).__name__})."

        # 5. Détection d'ambiguïté visuelle (voyant orange sans code alarme)
        q_lower = payload.question.lower()
        has_alarm_code = any(
            code in q_lower for code in ("al-01", "al-02", "al-03", "al-04", "diag-fc-01", "disc-02")
        )
        is_ambiguous_orange = (
            ("voyant orange" in q_lower or bool(payload.image_base64))
            and not has_alarm_code
            and "fig-" not in q_lower
        )

        # 6. Streaming de la réponse LLM
        yield _sse_event("status", {"step": "Rédaction de la réponse..."})
        context_text = "\n\n".join(
            f"[{e['document_id']} | p.{e['page']} | {e['element_id']}]\n{e['content']}"
            for e in evidences
        )

        sys_prompt = (
            "Tu es MaintiDoc, assistant de maintenance documentaire pour le simulateur SAN-LAB 2000. "
            "Réponds en français de façon claire et structurée UNIQUEMENT à partir des preuves fournies et de l'historique MCP. "
            "Ne génère pas de JSON. N'invente jamais une cause si un voyant orange n'a pas de code alarme précis."
        )
        user_prompt = (
            f"PREUVES DOCUMENTAIRES :\n{context_text}\n\n"
            f"ANALYSE VISUELLE :\n{json.dumps(vis_analysis, ensure_ascii=False) if vis_analysis else 'Aucune image fournie.'}\n\n"
            f"HISTORIQUE MCP :\n{mcp_context}\n\n"
            f"QUESTION :\n{payload.question}"
        )

        full_answer = ""
        async for chunk in stream_llm.astream([
            SystemMessage(content=sys_prompt),
            HumanMessage(content=user_prompt),
        ]):
            if chunk.content:
                cleaned = chunk.content.replace("</think>", "").replace("<think>", "")
                if cleaned:
                    full_answer += cleaned
                    yield _sse_event("token", {"text": cleaned})

        # 7. Validation déterministe finale + sérialisation JSON des citations
        raw_citations = [
            {
                "document_id": e["document_id"],
                "page": e["page"],
                "element_id": e["element_id"],
            }
            for e in evidences[:3]
        ]
        verified_objs, citation_errors = validate_citations(raw_citations, evidences)
        verified_citations = [c.model_dump() for c in verified_objs]

        proposed_action = None
        if payload.request_ticket and not is_ambiguous_orange:
            idem_seed = f"{user_id}|{equipment_id}|{payload.question[:45]}"
            proposed_action = {
                "action_type": "create_maintenance_ticket",
                "equipment_id": equipment_id,
                "title": f"Intervention {equipment_id} - {payload.question[:45]}",
                "description": full_answer[:400],
                "evidence_ids": [c["element_id"] for c in verified_citations],
                "idempotency_key": uuid.uuid5(uuid.NAMESPACE_DNS, idem_seed).hex[:24],
            }

        final_response = {
            "thread_id": thread_id,
            "status": "needs_clarification" if is_ambiguous_orange else "answered",
            "answer": full_answer,
            "citations": verified_citations,
            "uncertainties": [
                "Les significations d'alarmes sont spécifiques au simulateur pédagogique SAN-LAB 2000."
            ] + citation_errors,
            "clarification_question": (
                "Pouvez-vous préciser le code d'alarme exact affiché (ex: AL-01, AL-02, AL-04), le modèle et le composant concerné ?"
                if is_ambiguous_orange
                else None
            ),
            "proposed_action": proposed_action,
        }

        # Sauvegarde dans le checkpointer LangGraph pour que /approve-ticket fonctionne à l'identique
        config = {"configurable": {"thread_id": thread_id}}
        maintidoc_app_graph.update_state(
            config,
            {
                "user_id": user_id,
                "user_groups": payload.user_groups,
                "final_response": final_response,
            },
        )

        yield _sse_event("final", final_response)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/ingest")
async def trigger_ingestion() -> dict[str, Any]:
    """Indexe le manuel SAN-LAB 2000 dans la collection Qdrant dédiée."""
    count = await asyncio.to_thread(ingest_mantidoc_corpus)
    return {"status": "ok", "indexed_elements": count}


@router.post("/ask")
async def ask_maintidoc(payload: MaintiDocAskRequest) -> dict[str, Any]:
    """Exécute le graphe agentique MaintiDoc sans coupure de timeout prématurée."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "user_id": "tech_demo_01",
        "user_groups": payload.user_groups,
        "question": payload.question,
        "image_base64": payload.image_base64,
        "equipment_id": payload.equipment_id or "SAN-LAB-2000",
        "request_ticket": payload.request_ticket,
    }

    result_state = await maintidoc_app_graph.ainvoke(initial_state, config=config)

    response = result_state["final_response"]
    response["thread_id"] = thread_id
    return response


@router.post("/approve-ticket")
async def approve_ticket(approval: TicketApprovalRequest) -> dict[str, Any]:
    """Validation humaine explicite : crée le ticket via MCP uniquement après accord."""
    config = {"configurable": {"thread_id": approval.thread_id}}
    snapshot = maintidoc_app_graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Session introuvable ou expirée.")

    final_resp = snapshot.values.get("final_response", {})
    proposed = final_resp.get("proposed_action")
    if not proposed:
        raise HTTPException(status_code=400, detail="Aucun brouillon de ticket en attente.")

    if not approval.approved:
        return {"status": "cancelled", "message": "Création du ticket annulée par le technicien."}

    title = approval.modified_title or proposed["title"]
    description = approval.modified_description or proposed["description"]
    user_id = snapshot.values.get("user_id", "tech_demo_01")
    token = compute_approval_token(user_id, proposed["equipment_id"], title, description)

    mcp = MaintenanceMCPClient(max_calls=1)
    mcp_result = await mcp.create_ticket(
        equipment_id=proposed["equipment_id"],
        title=title,
        description=description,
        approval_token=token,
        idempotency_key=proposed["idempotency_key"],
        user_id=user_id,
    )
    return {
        "status": "ticket_created",
        "approval_token": token[:16],
        "mcp_response": mcp_result,
    }
