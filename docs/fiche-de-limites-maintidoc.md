# 📋 Fiche de Limites et Conditions d'Utilisation — MaintiDoc

**Système :** MaintiDoc (Assistant documentaire multimodal et agentique pour la maintenance)\
**Version du prototype :** 2.0 (`SAN-LAB 2000`)\
**Statut :** Prototype pédagogique / Démonstration — **Ne pas utiliser en production industrielle réelle**

---

## 1. Périmètre d'utilisation autorisé

MaintiDoc est conçu exclusivement comme un **outil d'aide documentaire** destiné aux techniciens et responsables de maintenance :

* **Consultation de documentation autorisée :** Recherche hybride (texte, tableaux Markdown et schémas techniques) dans le manuel pédagogique `SAN-MAN-001` (révision 1.1) couvrant l'architecture fictive `SAN-LAB 2000`.
* **Inspection visuelle assistée :** Analyse descriptive d'une photographie de panneau ou d'un schéma afin d'orienter la recherche documentaire.
* **Consultation d'historique et préparation de tickets (MCP) :** Lecture de l'historique d'interventions fictives (`INC-104` à `INC-130`) et génération d'un **brouillon de ticket** soumis à validation humaine explicite avant enregistrement.

---

## 2. Usages strictement hors périmètre et interdits

1. **Aucun pilotage ni action sur des équipements réels :** MaintiDoc ne possède aucune interface de commande matérielle. Il est strictement interdit de l'utiliser pour déclencher un basculement (*failover*), modifier un *zoning* Fibre Channel, supprimer un volume logique (*LUN*) ou lancer une reconstruction disque.
2. **Aucun diagnostic garanti :** Une réponse générée par l'assistant constitue une synthèse documentaire et ne remplace ni les procédures de sécurité constructeur, ni le jugement d'un technicien habilité sur site.
3. **Absence d'autonomie décisionnelle :** Aucune action externe (création de ticket MCP) ne peut être exécutée sans l'approbation humaine explicite de l'utilisateur authentifié.

---

## 3. Limites techniques et méthodologiques connues

### A. Nature fictive du corpus (`SAN-LAB 2000`)

* Tous les identifiants d'équipements (`SAN-LAB-2000`), codes d'alarmes (`AL-00` à `AL-04`), procédures (`DIAG-FC-01`, `DISC-02`, `PROC-SAN-01`) et incidents (`INC-104` à `INC-130`) sont **purement pédagogiques**.
* Les codes couleurs des voyants (Vert, Orange, Rouge) sont conventionnels pour ce simulateur et ne doivent jamais être extrapolés à une baie SAN réelle (Dell, NetApp, HPE, IBM, etc.).

### B. Limites de la vision par ordinateur et de CLIP

* **Similarité visuelle $\neq$ certitude technique :** L'encodeur `CLIP ViT-B-32` mesure une proximité sémantique globale entre images et textes (principalement en anglais). Un score de similarité élevé ne garantit pas qu'un schéma correspond au bon modèle matériel.
* **Ambiguïté des photographies :** Une photographie d'un voyant lumineux sans code d'alarme lisible, sans numéro de série ni contexte de panneau ne permet pas d'identifier la cause d'un incident. Dans ce cas, le système est programmé pour s'abstenir (`needs_clarification`).

### C. Limites des modèles de langage locaux (VLM / LLM)

* **Validation structurelle vs sémantique des citations :** Le contrôle automatique (`validate_citations`) garantit que chaque référence citée (`document_id`, `page`, `element_id`) existe réellement dans les preuves extraites de Qdrant, mais **ne garantit pas à 100 %** que le passage cité soutient sémantiquement l'ensemble de la phrase générée. Un contrôle humain reste indispensable.
* **Contraintes matérielles :** L'inférence locale sur CPU / 16 Go RAM avec `qwen3.5:4b` impose des plafonds stricts (contexte limité à 4 096 tokens, maximum 2 images par requête, timeout de 60 secondes) pouvant entraîner un refus de traitement sur des requêtes trop volumineuses.

---

## 4. Résumé des garde-fous actifs

| Risque identifié | Protection implémentée dans le prototype | Limite résiduelle |
| :--- | :--- | :--- |
| **Fuite entre groupes d'accès** | Filtrage RBAC obligatoire sur `access_groups` avant récupération Qdrant et côté serveur MCP. | Dépend de la bonne attribution des rôles lors de l'ingestion des documents. |
| **Injection de prompt (texte / OCR)** | Détection par motifs dans `guardrails.py` et consignes système isolant les documents comme données non fiables. | Une attaque obfusquée inédite peut contourner les règles statiques. |
| **Création abusive de tickets** | Interruption LangGraph (HITL), jeton SHA-256 lié au contenu exact et clé d'idempotence anti-doublon. | Nécessite la vigilance de l'opérateur lors de la relecture du brouillon. |