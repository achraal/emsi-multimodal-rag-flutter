"""Serveur MCP Maintenance exposant l'historique et la création contrôlée de tickets."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from db.init_db import DB_PATH, init_database

# Garantir l'existence de la base au démarrage du serveur MCP
if not DB_PATH.exists():
    init_database()

mcp = FastMCP("maintidoc-maintenance-server")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _verify_access(conn: sqlite3.Connection, equipment_id: str, user_groups: list[str]) -> bool:
    """Vérifie côté serveur MCP que l'utilisateur est habilité sur l'équipement."""
    row = conn.execute(
        "SELECT allowed_groups FROM equipments WHERE equipment_id = ?",
        (equipment_id,),
    ).fetchone()
    if not row:
        return False
    allowed = set(row["allowed_groups"].split(","))
    return bool(allowed.intersection(set(user_groups)))


def _expected_token(user_id: str, equipment_id: str, title: str, description: str) -> str:
    payload = f"{user_id}|{equipment_id}|{title.strip()}|{description.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@mcp.tool()
def get_equipment_history(equipment_id: str, user_groups: list[str]) -> str:
    """Consulte l'historique des interventions passées sur un équipement autorisé."""
    conn = _get_conn()
    try:
        if not _verify_access(conn, equipment_id, user_groups):
            return json.dumps(
                {"error": "ACCESS_DENIED", "message": f"Accès refusé pour {equipment_id}."},
                ensure_ascii=False,
            )
        rows = conn.execute(
            """
            SELECT ticket_id, incident_date, asset, observation
            FROM intervention_history
            WHERE equipment_id = ?
            ORDER BY incident_date DESC
            """,
            (equipment_id,),
        ).fetchall()
        return json.dumps([dict(r) for r in rows], ensure_ascii=False)
    finally:
        conn.close()


@mcp.tool()
def get_open_tickets(equipment_id: str, user_groups: list[str]) -> str:
    """Liste les tickets de maintenance actuellement ouverts pour éviter les doublons."""
    conn = _get_conn()
    try:
        if not _verify_access(conn, equipment_id, user_groups):
            return json.dumps(
                {"error": "ACCESS_DENIED", "message": f"Accès refusé pour {equipment_id}."},
                ensure_ascii=False,
            )
        rows = conn.execute(
            """
            SELECT ticket_id, title, status, created_by, created_at
            FROM tickets
            WHERE equipment_id = ? AND status = 'OPEN'
            ORDER BY created_at DESC
            """,
            (equipment_id,),
        ).fetchall()
        return json.dumps([dict(r) for r in rows], ensure_ascii=False)
    finally:
        conn.close()


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    idempotency_key: str,
    user_id: str,
) -> str:
    """Crée un ticket de maintenance uniquement après approbation humaine vérifiée."""
    if not approval_token or len(approval_token) != 64:
        return json.dumps(
            {"error": "APPROVAL_REQUIRED", "message": "Jeton d'approbation humaine manquant ou invalide."},
            ensure_ascii=False,
        )

    expected = _expected_token(user_id, equipment_id, title, description)
    if approval_token != expected:
        return json.dumps(
            {
                "error": "APPROVAL_MISMATCH",
                "message": "Le contenu du ticket a été modifié après approbation. Nouvelle validation requise.",
            },
            ensure_ascii=False,
        )

    conn = _get_conn()
    try:
        # Vérification d'idempotence (aucune création en double)
        existing = conn.execute(
            "SELECT ticket_id, status FROM tickets WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            return json.dumps(
                {
                    "status": "ALREADY_EXISTS",
                    "ticket_id": existing["ticket_id"],
                    "message": "Ticket déjà créé pour cette clé d'idempotence.",
                },
                ensure_ascii=False,
            )

        ticket_id = f"TCK-{uuid.uuid4().hex[:6].upper()}"
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, equipment_id, title, description, status,
                created_by, approval_token, idempotency_key
            )
            VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?)
            """,
            (ticket_id, equipment_id, title.strip(), description.strip(), user_id, approval_token, idempotency_key),
        )
        conn.commit()
        return json.dumps(
            {
                "status": "CREATED",
                "ticket_id": ticket_id,
                "equipment_id": equipment_id,
                "title": title.strip(),
            },
            ensure_ascii=False,
        )
    finally:
        conn.close()


if __name__ == "__main__":
    mcp.run(transport="stdio")
