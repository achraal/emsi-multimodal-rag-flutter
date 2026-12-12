"""Initialisation de la base SQLite MaintiDoc avec les données SAN-LAB-2000."""
from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "maintenance.db"


def init_database() -> None:
    """Crée les tables et insère le jeu de données initial du manuel SAN-MAN-001."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS equipments (
            equipment_id TEXT PRIMARY KEY,
            family TEXT NOT NULL,
            description TEXT NOT NULL,
            allowed_groups TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS intervention_history (
            ticket_id TEXT PRIMARY KEY,
            equipment_id TEXT NOT NULL,
            incident_date TEXT NOT NULL,
            asset TEXT NOT NULL,
            observation TEXT NOT NULL,
            FOREIGN KEY (equipment_id) REFERENCES equipments(equipment_id)
        );

        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY,
            equipment_id TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL,
            created_by TEXT NOT NULL,
            approval_token TEXT NOT NULL,
            idempotency_key TEXT UNIQUE NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (equipment_id) REFERENCES equipments(equipment_id)
        );
        """
    )

    # Équipement SAN-LAB-2000
    cur.execute(
        """
        INSERT OR IGNORE INTO equipments (equipment_id, family, description, allowed_groups)
        VALUES (?, ?, ?, ?)
        """,
        (
            "SAN-LAB-2000",
            "SAN-LAB-2000",
            "Baie de stockage fictive à deux contrôleurs (A et B) et deux fabrics Fibre Channel",
            "tech_san,admin_maintenance",
        ),
    )

    # Historique fictif issu de la section 6 du manuel SAN-MAN-001
    seed_history = [
        ("INC-104", "SAN-LAB-2000", "2026-09-18", "Fabric A", "Perte temporaire de chemin HBA1 ; surveillance"),
        ("INC-117", "SAN-LAB-2000", "2026-10-02", "Disque B03", "Pre-alerte ; examen du groupe de protection"),
        ("INC-125", "SAN-LAB-2000", "2026-10-20", "Volume VOL-DB", "Capacite a 88 % ; analyse de tendance"),
        ("INC-130", "SAN-LAB-2000", "2026-10-25", "Controleur B", "Evenement non reproductible ; suivi"),
    ]
    cur.executemany(
        """
        INSERT OR IGNORE INTO intervention_history
        (ticket_id, equipment_id, incident_date, asset, observation)
        VALUES (?, ?, ?, ?, ?)
        """,
        seed_history,
    )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_database()
    print(f"[MCP Maintenance] Base initialisée avec succès : {DB_PATH}")
