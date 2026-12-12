"""Routes FastAPI dédiées à l'assistant MaintiDoc (/mantidoc/*)."""
from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException

from src.mantidoc.graph import maintidoc_app_graph
from src.mantidoc.guardrails import compute_approval_token
from src.mantidoc.ingestion import ingest_mantidoc_corpus
from src.mantidoc.mcp_client import MaintenanceMCPClient
from src.mantidoc.schemas import MaintiDocAskRequest, TicketApprovalRequest

router = APIRouter(prefix="/mantidoc", tags=["MaintiDoc Assistant"])


@router.post("/ingest")
async def trigger_ingestion() -> dict[str, Any]:
    """Indexe le manuel SAN-LAB 2000 dans la collection Qdrant dédiée."""
    count = await asyncio.to_thread(ingest_mantidoc_corpus)
    return {"status": "ok", "indexed_elements": count}


@router.post("/ask")
async def ask_maintidoc(payload: MaintiDocAskRequest) -> dict[str, Any]:
    """Exécute le graphe agentique MaintiDoc (timeout strict 60s)."""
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

    try:
        result_state = await asyncio.wait_for(
            maintidoc_app_graph.ainvoke(initial_state, config=config),
            timeout=60.0,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Budget temps de 60s dépassé.")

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
