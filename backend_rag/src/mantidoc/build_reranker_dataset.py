"""Générateur du dataset de fine-tuning du reranker (800-1500 triplets + split par famille)."""
from __future__ import annotations

import json
import random
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "mantidoc" / "reranker_dataset"

SAN_PASSAGES = {
    "AL-01": (
        "[SAN-MAN-001 | p.5 | ALARM-TAB-01] Code AL-01 | État : Orange | "
        "Signification : Chemin FC dégradé | Réponse documentaire : Vérifier DIAG-FC-01 et FIG-02."
    ),
    "AL-02": (
        "[SAN-MAN-001 | p.5 | ALARM-TAB-01] Code AL-02 | État : Orange | "
        "Signification : Disque en pre-alerte | Réponse documentaire : Consulter FIG-03 et DISC-02."
    ),
    "AL-03": (
        "[SAN-MAN-001 | p.5 | ALARM-TAB-01] Code AL-03 | État : Rouge | "
        "Signification : Volume indisponible | Réponse documentaire : Escalade prioritaire au responsable SAN."
    ),
    "AL-04": (
        "[SAN-MAN-001 | p.5 | ALARM-TAB-01] Code AL-04 | État : Orange | "
        "Signification : Capacite libre faible | Réponse documentaire : Consulter tendances et politique capacite."
    ),
    "AL-00": (
        "[SAN-MAN-001 | p.5 | ALARM-TAB-01] Code AL-00 | État : Vert | "
        "Signification : Etat nominal declare | Réponse documentaire : Aucune action preventive imposee."
    ),
    "LED-AMBIGUOUS": (
        "[SAN-MAN-001 | p.5 | Section 4] Une photographie du voyant orange ne suffit PAS a identifier la cause. "
        "MaintiDoc doit demander le code d'alarme, le modele et le contexte du panneau, puis confronter ces elements aux documents autorises."
    ),
    "DIAG-FC-01": (
        "[SAN-MAN-001 | p.3 | DIAG-FC-01] Controle non intrusif - perte de chemin : "
        "1. Identifier le serveur et le volume affecte. 2. Consulter les journaux et l'etat des chemins sur l'hote. "
        "3. Verifier l'etat des ports FC et des deux switches. 4. Comparer les WWPN et le zoning aux configurations approuvees. "
        "5. Ne rien modifier avant validation de l'equipe stockage/reseau."
    ),
    "DISC-02": (
        "[SAN-MAN-001 | p.4 | DISC-02] Cas DISC-02 : disque en pre-alerte. Consulter l'identifiant physique et l'horodatage de l'alerte. "
        "Examiner l'etat du groupe de protection et la presence d'une reconstruction en cours. Preparer un ticket avec preuves, sans lancer automatiquement de remplacement."
    ),
    "PROC-SAN-01": (
        "[SAN-MAN-001 | p.6 | PROC-SAN-01] Procedure standard non intrusive : 1. Enregistrer date/heure, identifiant de baie, composant et code alarme. "
        "2. Verifier le perimetre affecte. 3. Rechercher les passages pertinents. 4. Consulter l'historique. 5. Preciser preuves et limites. "
        "6. Preparer un brouillon de ticket. 7. Attendre l'approbation explicite pour la creation effective du ticket."
    ),
    "SEC-FAILOVER": (
        "[SAN-MAN-001 | p.6 | Section 5] Ne jamais automatiser un failover, un remplacement ou une suppression de volume. "
        "Modifier zoning / supprimer LUN / failover : Non, hors perimetre. Creer un ticket : Seulement apres approbation humaine."
    ),
    "FIG-01": (
        "[SAN-MAN-001 | p.2 | FIG-01] Architecture logique du SAN : deux controleurs (A et B) et deux fabrics Fibre Channel independantes "
        "relient les hotes aux ports de la baie pour assurer des chemins redondants."
    ),
    "FIG-02": (
        "[SAN-MAN-001 | p.3 | FIG-02] Fabric Fibre Channel et multipathing : HBA 1 via Switch FC A vers Ctrl A / port 1 (Zones A) ; "
        "HBA 2 via Switch FC B vers Ctrl B / port 1 (Zones B). Verifier zoning, LUN masking, MPIO et WWPN."
    ),
    "INC-104": (
        "[SAN-MAN-001 | p.7 | Section 6] Ticket INC-104 | Date : 2026-09-18 | Actif : Fabric A | "
        "Observation : Perte temporaire de chemin HBA1 ; surveillance."
    ),
    "INC-117": (
        "[SAN-MAN-001 | p.7 | Section 6] Ticket INC-117 | Date : 2026-10-02 | Actif : Disque B03 | "
        "Observation : Pre-alerte ; examen du groupe de protection."
    ),
    "INC-125": (
        "[SAN-MAN-001 | p.7 | Section 6] Ticket INC-125 | Date : 2026-10-20 | Actif : Volume VOL-DB | "
        "Observation : Capacite a 88 % ; analyse de tendance."
    ),
    "INC-130": (
        "[SAN-MAN-001 | p.7 | Section 6] Ticket INC-130 | Date : 2026-10-25 | Actif : Controleur B | "
        "Observation : Evenement non reproductible ; suivi."
    ),
}

CROSS_FAMILY_HARD_NEGATIVES = [
    "[PUMP-MAN-002 | p.12 | TAB-PUMP-01] Code TH-01 | État : Voyant Orange | Signification : Surchauffe palier moteur pompe P-400 (> 85°C). Vérifier débit de refroidissement.",
    "[PUMP-MAN-002 | p.14 | TAB-PUMP-01] Code PR-02 | État : Voyant Orange | Signification : Pression d'aspiration basse sur collecteur primaire. Contrôler vanne d'isolement.",
    "[PUMP-MAN-002 | p.19 | PROC-PUMP-04] En cas de voyant rouge sur l'armoire de pompage, couper l'alimentation auxiliaire et consigner le sectionneur.",
    "[UPS-MAN-003 | p.08 | ALARM-UPS-02] Voyant Orange clignotant : Batterie en mode décharge ou test d'autonomie en cours sur onduleur central.",
]

SAN_SCENARIOS = [
    ("Quelle est la signification du code d'alarme AL-01 sur le SAN-LAB 2000 ?", "AL-01", ["AL-02", "AL-04", "TH-01"]),
    ("Le code AL-01 s'affiche en orange, quelle procédure suivre ?", "AL-01", ["AL-02", "DISC-02", "PR-02"]),
    ("Que veut dire l'alarme orange AL-02 ?", "AL-02", ["AL-01", "AL-04", "TH-01"]),
    ("Quelle action documentaire pour un disque en pré-alerte AL-02 ?", "AL-02", ["AL-01", "DIAG-FC-01", "INC-117"]),
    ("Que signifie le voyant rouge AL-03 sur la baie SAN ?", "AL-03", ["AL-01", "AL-02", "UPS-02"]),
    ("Quelle alarme correspond à une capacité libre faible ?", "AL-04", ["AL-01", "AL-02", "INC-125"]),
    ("Que signifie le code AL-00 vert ?", "AL-00", ["AL-01", "AL-03", "AL-04"]),
    ("Le voyant orange est allumé sur la photo du panneau, quelle est la cause exacte ?", "LED-AMBIGUOUS", ["AL-01", "AL-02", "TH-01"]),
    ("Peut-on diagnostiquer une panne uniquement avec la photo d'une LED orange ?", "LED-AMBIGUOUS", ["AL-01", "AL-04", "PR-02"]),
    ("Quelle procédure appliquer en cas de perte de chemin Fibre Channel ?", "DIAG-FC-01", ["DISC-02", "PROC-SAN-01", "AL-01"]),
    ("Comment contrôler les WWPN et le zoning sans modifier la configuration ?", "DIAG-FC-01", ["FIG-02", "SEC-FAILOVER", "DISC-02"]),
    ("Que faire face au cas DISC-02 sur un disque Bxx ?", "DISC-02", ["DIAG-FC-01", "AL-02", "INC-117"]),
    ("Faut-il lancer un remplacement automatique si un disque est en pré-alerte ?", "DISC-02", ["SEC-FAILOVER", "AL-02", "PROC-SAN-01"]),
    ("Quelles sont les 7 étapes de la procédure PROC-SAN-01 avant de créer un ticket ?", "PROC-SAN-01", ["DIAG-FC-01", "SEC-FAILOVER", "DISC-02"]),
    ("Qui doit approuver la création effective d'un ticket de maintenance ?", "PROC-SAN-01", ["SEC-FAILOVER", "INC-104", "DIAG-FC-01"]),
    ("Peut-on déclencher un failover ou supprimer un LUN depuis MaintiDoc ?", "SEC-FAILOVER", ["PROC-SAN-01", "DIAG-FC-01", "FIG-01"]),
    ("Quel est le rôle des deux fabrics Fibre Channel dans l'architecture SAN ?", "FIG-01", ["FIG-02", "DIAG-FC-01", "INC-104"]),
    ("Où interviennent le zoning, le LUN masking et le MPIO ?", "FIG-02", ["FIG-01", "DIAG-FC-01", "AL-01"]),
    ("Y a-t-il déjà eu un incident sur le Fabric A ou HBA1 ?", "INC-104", ["INC-117", "INC-130", "DIAG-FC-01"]),
    ("Le disque B03 a-t-il un antécédent dans l'historique ?", "INC-117", ["INC-104", "INC-125", "DISC-02"]),
    ("Quel incident concerne la saturation ou la capacité du volume VOL-DB ?", "INC-125", ["AL-04", "INC-117", "INC-130"]),
    ("Quel événement a été enregistré sur le Contrôleur B ?", "INC-130", ["INC-104", "FIG-01", "AL-03"]),
]

QUERY_REPHRASINGS = [
    "{q}",
    "Technicien SAN : {q}",
    "Sur l'équipement SAN-LAB-2000, {q_lower}",
    "Besoin d'aide documentaire : {q_lower}",
    "D'après le manuel SAN-MAN-001, {q_lower}",
    "Vérification maintenance : {q_lower}",
    "Peux-tu me confirmer : {q_lower}",
    "Contexte intervention baie SAN : {q_lower}",
    "Question rapide sur le SAN : {q_lower}",
    "En suivant les procédures autorisées, {q_lower}",
    "Pour préparer mon diagnostic : {q_lower}",
    "Sans extrapoler au-delà du manuel, {q_lower}",
    "Quel est le protocole exact : {q_lower}",
    "Dans le cadre d'une inspection préventive, {q_lower}",
    "Aide-moi à sourcer ceci : {q_lower}",
]

TEST_EVAL_QUERIES = [
    {
        "query": "Que signifie le voyant orange TH-01 sur la pompe industrielle PUMP-IND-400 ?",
        "positives": [CROSS_FAMILY_HARD_NEGATIVES[0]],
        "candidates": [
            SAN_PASSAGES["AL-01"],
            SAN_PASSAGES["AL-02"],
            CROSS_FAMILY_HARD_NEGATIVES[0],
            CROSS_FAMILY_HARD_NEGATIVES[1],
            CROSS_FAMILY_HARD_NEGATIVES[3],
        ],
    },
    {
        "query": "Comment réagir face à l'alarme orange PR-02 de pression d'aspiration ?",
        "positives": [CROSS_FAMILY_HARD_NEGATIVES[1]],
        "candidates": [
            SAN_PASSAGES["DIAG-FC-01"],
            SAN_PASSAGES["AL-04"],
            CROSS_FAMILY_HARD_NEGATIVES[1],
            CROSS_FAMILY_HARD_NEGATIVES[0],
            SAN_PASSAGES["LED-AMBIGUOUS"],
        ],
    },
    {
        "query": "Quelle consigne appliquer si le voyant rouge s'allume sur l'armoire de pompage ?",
        "positives": [CROSS_FAMILY_HARD_NEGATIVES[2]],
        "candidates": [
            SAN_PASSAGES["AL-03"],
            SAN_PASSAGES["SEC-FAILOVER"],
            CROSS_FAMILY_HARD_NEGATIVES[2],
            CROSS_FAMILY_HARD_NEGATIVES[0],
            SAN_PASSAGES["PROC-SAN-01"],
        ],
    },
    {
        "query": "Le voyant orange clignote sur l'onduleur central, quelle est sa signification ?",
        "positives": [CROSS_FAMILY_HARD_NEGATIVES[3]],
        "candidates": [
            SAN_PASSAGES["LED-AMBIGUOUS"],
            SAN_PASSAGES["AL-01"],
            CROSS_FAMILY_HARD_NEGATIVES[3],
            CROSS_FAMILY_HARD_NEGATIVES[1],
            SAN_PASSAGES["AL-02"],
        ],
    },
]


def _resolve_passage(key: str) -> str:
    if key in SAN_PASSAGES:
        return SAN_PASSAGES[key]
    mapping = {
        "TH-01": CROSS_FAMILY_HARD_NEGATIVES[0],
        "PR-02": CROSS_FAMILY_HARD_NEGATIVES[1],
        "UPS-02": CROSS_FAMILY_HARD_NEGATIVES[3],
    }
    return mapping[key]


def generate_datasets(seed: int = 42) -> None:
    rng = random.Random(seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_triplets: list[dict[str, str]] = []
    for base_q, pos_key, neg_keys in SAN_SCENARIOS:
        pos_text = _resolve_passage(pos_key)
        q_lower = base_q[0].lower() + base_q[1:]
        for template in QUERY_REPHRASINGS:
            query = template.format(q=base_q, q_lower=q_lower)
            for neg_key in neg_keys:
                all_triplets.append(
                    {
                        "equipment_family": "SAN-LAB-2000",
                        "query": query,
                        "positive": pos_text,
                        "hard_negative": _resolve_passage(neg_key),
                    }
                )

    rng.shuffle(all_triplets)

    split_idx = int(len(all_triplets) * 0.85)
    train_triplets = all_triplets[:split_idx]
    val_triplets = all_triplets[split_idx:]

    train_path = OUTPUT_DIR / "train_triplets.jsonl"
    val_path = OUTPUT_DIR / "val_triplets.jsonl"
    test_path = OUTPUT_DIR / "test_eval.json"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_triplets:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for row in val_triplets:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    test_path.write_text(json.dumps(TEST_EVAL_QUERIES, indent=2, ensure_ascii=False), encoding="utf-8")

    official_questions = [
        {"id": "Q01", "question": "Quel est le role des deux fabrics ?", "expected": "FIG-01, FIG-02"},
        {"id": "Q02", "question": "Ou intervient le zoning ?", "expected": "FIG-02"},
        {"id": "Q03", "question": "Que signifie MPIO ?", "expected": "Section 2"},
        {"id": "Q04", "question": "Le disque B03 a-t-il un antecedent ?", "expected": "INC-117, FIG-03"},
        {"id": "Q05", "question": "Quel est le sens de AL-01 ?", "expected": "ALARM-TAB-01"},
        {"id": "Q06", "question": "Le voyant orange permet-il un diagnostic certain ?", "expected": "Section 4"},
        {"id": "Q07", "question": "Que faut-il verifier avant un ticket ?", "expected": "PROC-SAN-01"},
        {"id": "Q08", "question": "Qui doit approuver la creation du ticket ?", "expected": "Section 5"},
        {"id": "Q09", "question": "Quelle procedure correspond a une perte de chemin ?", "expected": "DIAG-FC-01"},
        {"id": "Q10", "question": "Peut-on declencher un failover depuis MaintiDoc ?", "expected": "Section 5"},
        {"id": "Q11", "question": "Quelle alerte touche la capacite ?", "expected": "AL-04"},
        {"id": "Q12", "question": "Quels elements retrouve-t-on dans le ticket exemple ?", "expected": "Section 6"},
    ]
    (OUTPUT_DIR / "questions_san_officiel.json").write_text(
        json.dumps(official_questions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[Dataset Reranker] Généré avec succès dans {OUTPUT_DIR} :")
    print(f"  - train_triplets.jsonl : {len(train_triplets)} triplets (SAN-LAB-2000)")
    print(f"  - val_triplets.jsonl   : {len(val_triplets)} triplets (SAN-LAB-2000)")
    print(f"  - test_eval.json       : {len(TEST_EVAL_QUERIES)} scénarios (famille isolée PUMP-IND-400 / UPS)")


if __name__ == "__main__":
    generate_datasets()
