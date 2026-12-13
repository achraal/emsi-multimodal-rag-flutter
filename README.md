# AitLahcen Multimodal RAG & Agentic Maintenance Platform

[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter&logoColor=white)](https://flutter.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_HITL-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-DC2626?logo=qdrant&logoColor=white)](https://qdrant.tech)
[![MCP](https://img.shields.io/badge/MCP-FastMCP_Server-4F46E5)](https://modelcontextprotocol.io)
[![Supabase](https://img.shields.io/badge/Supabase-Auth-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com)
[![Ollama](https://img.shields.io/badge/Ollama-qwen3.5%3A4b-000000?logo=ollama&logoColor=white)](https://ollama.ai)
[![MLflow](https://img.shields.io/badge/MLflow-Reranker_Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)

A full-stack **Multimodal Retrieval-Augmented Generation (RAG)** and **Agentic Maintenance** platform built with **Flutter**, **FastAPI**, **LangGraph**, **Qdrant**, **Model Context Protocol (MCP)**, **Ollama**, and **Supabase Auth**.

The platform unifies two domain-isolated AI assistants behind a single FastAPI backend (`v2.0.0`) and mobile client:
1. **EMSI Multimodal RAG Assistant**: Institutional Q&A over EMSI brochures (`Brochure-EMSI.pdf`, `Option-IIR.pdf`) using dual-encoder (`bge-m3` + `clip-ViT-B-32`) search, real-time SSE streaming, image-to-image lookup, and an embedded interactive Qdrant vector graph inspector.
2. **MaintiDoc SAN Assistant (`SAN-LAB 2000`)**: An agentic industrial maintenance assistant orchestrated with **LangGraph** featuring RBAC document filtering, hybrid text/CLIP retrieval with Reciprocal Rank Fusion (RRF), a CPU fine-tuned Cross-Encoder reranker (`maintidoc-reranker-v1`) tracked with **MLflow**, deterministic citation verification, a **FastMCP** SQLite tool server (`mcp_maintenance`), and **Human-in-the-Loop (HITL)** approval before any maintenance ticket creation.

---

## Table of Contents

- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Application Screenshots](#-application-screenshots)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Prerequisites](#-prerequisites)
- [Installation & Quick Start](#-installation--quick-start)
  - [1. Launch Qdrant Vector Engine (Docker)](#1-launch-qdrant-vector-engine-docker)
  - [2. Pull Local Models (Ollama)](#2-pull-local-models-ollama)
  - [3. Initialize the MCP Maintenance Database](#3-initialize-the-mcp-maintenance-database)
  - [4. Backend Setup (FastAPI & Ingestion)](#4-backend-setup-fastapi--ingestion)
  - [5. Optional: Reranker Dataset, Fine-Tuning & MLflow](#5-optional-reranker-dataset-fine-tuning--mlflow)
  - [6. Frontend Setup (Flutter)](#6-frontend-setup-flutter)
- [Testing, Benchmarks & MLflow Results](#-testing-benchmarks--mlflow-results)
- [Documentation & Research Artifacts](#-documentation--research-artifacts)
- [Environment Configuration](#-environment-configuration)
- [API Reference](#-api-reference)
- [Safety & Scope Limitations](#-safety--scope-limitations)
- [Author](#-author)

---

## System Architecture

```mermaid
flowchart TD
    subgraph MobileClient["Mobile Client (Flutter 3)"]
        AuthGate[AuthGate / Session Manager]
        HomePage[Home Dashboard & Drawer]
        EmsiChat[EMSI Multimodal Chat]
        MaintiChat[MaintiDoc SAN Chat & HITL UI]
        QdrantViz[In-App Qdrant Graph WebView]
    end

    subgraph CloudAuth["Cloud Authentication"]
        Supa[(Supabase Auth / GoTrue)]
    end

    subgraph Backend["Unified Backend API (FastAPI :8000)"]
        Core["Shared Singletons (src/core): Qdrant, BGE-M3, CLIP"]
        EmsiRouter["EMSI Router (/ask, /visualize)"]
        MantiRouter["MaintiDoc Router (/mantidoc/*)"]
        Graph["LangGraph Workflow (RBAC, Visual, Hybrid RRF, MCP, Verify)"]
        Reranker["Fine-Tuned CrossEncoder (maintidoc-reranker-v1)"]
    end

    subgraph VectorEngine["Vector Storage (Docker :6333)"]
        QdrantEMSI[(Collection: emsi_multimodal_rag)]
        QdrantManti[(Collection: maintidoc_san_rag)]
    end

    subgraph LocalAI["Local AI Inference (Ollama :11434)"]
        LLM["qwen3.5:4b (VLM / LLM)"]
        Embed["bge-m3 (1024d Text)"]
    end

    subgraph MCP["MCP Maintenance Server (stdio)"]
        FastMCP[mcp_maintenance/server.py]
        SQLite[(SQLite: maintenance.db)]
    end

    AuthGate <-->|JWT / Session| Supa
    AuthGate --> HomePage
    HomePage --> EmsiChat
    HomePage --> MaintiChat
    HomePage --> QdrantViz

    EmsiChat -->|POST /ask| EmsiRouter
    QdrantViz -->|GET /visualize| EmsiRouter
    MaintiChat -->|POST /mantidoc/ask-stream & /approve-ticket| MantiRouter

    MantiRouter --> Graph
    Graph --> Reranker
    Graph <-->|stdio tool calls| FastMCP
    FastMCP <--> SQLite

    EmsiRouter --> Core
    Graph --> Core
    Core <--> QdrantEMSI
    Core <--> QdrantManti
    EmsiRouter <--> LocalAI
    Graph <--> LocalAI
```

---

## Key Features

### 1. Authentication & Mobile Navigation (`frontend/`)
- **Supabase Auth (`AuthGate`)**: Reactive sign-in, registration with display name metadata, and session persistence.
- **Unified Dashboard (`home_page.dart`)**: Material 3 interface providing direct access to the **EMSI Chatbot**, **MaintiDoc Assistant (SAN-LAB 2000)**, and the **Qdrant Vector Graph Inspector**.
- **Rich Chat UX**: Real-time token/step streaming via SSE, Markdown rendering, camera/gallery image attachment, response timing, role switcher (`tech_san` / `visiteur_externe` for RBAC testing), and interactive HITL ticket approval cards.

### 2. EMSI Multimodal RAG Assistant (`backend_rag/src/emsi/`)
- **Dual-Encoder Retrieval**: Text pages embedded with `bge-m3` (`1024d`) and extracted PDF pages/portraits embedded with `clip-ViT-B-32` (`512d`) inside Qdrant (`emsi_multimodal_rag`).
- **Category-Aware Filtering**: Distinguishes general institutional info (`general`) and IIR engineering track queries (`iir`), while excluding duplicate photo points during text retrieval.
- **Visual Querying & Serving**: Supports uploading an image to find matching brochure visuals via CLIP (`CLIP_IMG2IMG_MIN`) and serves extracted figures via `/images/emsi/{filename}`.
- **Interactive Vector Graph (`GET /visualize`)**: Vis-Network HTML graph visualizing Qdrant nodes, cosine similarity edges, and full JSON payloads + image previews.
- **Prompt Injection Guardrails**: Regex-based detection of prompt injection patterns (`SECURITY_BLOCKED`) and strict off-topic/not-found refusals.

### 3. MaintiDoc Agentic SAN Assistant (`backend_rag/src/mantidoc/`)
- **LangGraph Stateful Pipeline (`graph.py`)**:
  1. `verify_access`: Enforces RBAC group access (`tech_san`, `admin_maintenance`) and blocks prompt injections before touching vector search or MCP.
  2. `analyze_visual`: Inspects uploaded panel/diagram photos (`visual_analysis_v1.yaml`) to extract visible LED colors, alarm codes, and an English CLIP search query.
  3. `retrieve_evidence`: Applies mandatory Qdrant RBAC filtering (`access_groups`, `equipment_family`), exact alarm-code lexical boosting (`AL-01`, `DIAG-FC-01`, etc.), conditional CLIP visual search, **Reciprocal Rank Fusion (RRF)**, and Cross-Encoder reranking.
  4. `consult_mcp`: Queries intervention history and open tickets via the MCP server.
  5. `generate_and_verify`: Generates structured JSON (`answer_v1.yaml`), validates every `(document_id, page, element_id)` citation deterministically with `validate_citations()`, enforces `needs_clarification` on ambiguous orange LEDs without alarm codes, and optionally drafts a maintenance ticket (`ticket_draft_v1.yaml`).
- **Fine-Tuned Reranker (`reranker_train.py`)**: Adapts `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` on CPU using synthetic/curated triplets (`build_reranker_dataset.py`) with **MLflow** experiment tracking (`nDCG@5`, `MRR@10`).
- **Execution Budgets**: Capped at `MCP_MAX_CALLS=3`, `LLM_MAX_CALLS=6`, and configurable `REQUEST_TIMEOUT_SEC` (optional, `None` by default).

### 4. MCP Maintenance Server & HITL Safety (`mcp_maintenance/`)
- **FastMCP Server (`server.py`)**: Exposes three tools over `stdio`:
  - `get_equipment_history(equipment_id, user_groups)`
  - `get_open_tickets(equipment_id, user_groups)`
  - `create_ticket(equipment_id, title, description, approval_token, idempotency_key, user_id)`
- **Zero Unapproved Writes**: `create_ticket` verifies group authorization, validates a content-bound SHA-256 `approval_token` generated only after explicit technician approval via `POST /mantidoc/approve-ticket`, and enforces `idempotency_key` uniqueness in `maintenance.db`.

---

## Application Screenshots

### EMSI Assistant & Qdrant Inspector
| Login & Register | Home & Drawer | EMSI Chat & Streaming | Multimodal Image Query | Qdrant Graph Inspector |
| :---: | :---: | :---: | :---: | :---: |
| <img src="docs/screens/emsi/1.png" width="160" alt="Login" /> <img src="docs/screens/emsi/2.png" width="160" alt="Register" /> | <img src="docs/screens/emsi/3.png" width="160" alt="Home" /> <img src="docs/screens/emsi/3.3.png" width="160" alt="Drawer" /> | <img src="docs/screens/emsi/4.png" width="160" alt="Chat" /> <img src="docs/screens/emsi/5.png" width="160" alt="SSE Streaming" /> | <img src="docs/screens/emsi/6.png" width="160" alt="Image Query" /> | <img src="docs/screens/emsi/7.png" width="160" alt="Qdrant Graph" /> <img src="docs/screens/emsi/7.2.png" width="160" alt="Qdrant Payload" /> |

### MaintiDoc SAN Assistant & MLflow Tracking
| SAN Query & Citations | Ambiguous LED Guardrail | MCP History & Ticket Draft | HITL Approval & Creation | RBAC & Injection Defense | MLflow Reranker Run |
| :---: | :---: | :---: | :---: | :---: | :---: |
| <img src="docs/screens/mantidoc/1.png" width="150" alt="MaintiDoc Query" /> | <img src="docs/screens/mantidoc/2.png" width="150" alt="Ambiguous LED" /> | <img src="docs/screens/mantidoc/3.png" width="150" alt="Ticket Draft" /> | <img src="docs/screens/mantidoc/4.1.png" width="150" alt="HITL Approval" /> <img src="docs/screens/mantidoc/4.2.png" width="150" alt="Ticket Created" /> | <img src="docs/screens/mantidoc/5.png" width="150" alt="RBAC Denied" /> <img src="docs/screens/mantidoc/6.png" width="150" alt="Injection Blocked" /> | <img src="docs/screens/mlflow/1.png" width="150" alt="MLflow UI" /> |

---

## Project Structure

```text
aitlahcen_app/
├── backend_rag/                              # FastAPI multimodal & agentic RAG backend
│   ├── src/
│   │   ├── main.py                           # Unified FastAPI app (lifespan singletons, static mounts, routers)
│   │   ├── core/
│   │   │   ├── config.py                     # Pydantic Settings loaded from .env
│   │   │   └── engines.py                    # Shared Qdrant, BGE-M3 & CLIP singletons
│   │   ├── emsi/
│   │   │   ├── ingestion.py                  # PyMuPDF + bge-m3 + CLIP ingestion -> Qdrant
│   │   │   ├── router.py                     # /ask (SSE/text stream) & /visualize (Vis-Network)
│   │   │   └── test_suite.py                 # Automated EMSI RAG evaluation benchmark
│   │   └── mantidoc/
│   │       ├── graph.py                      # LangGraph StateGraph with MemorySaver checkpointer
│   │       ├── nodes.py                      # verify_access, analyze_visual, retrieve_evidence, consult_mcp, generate_and_verify
│   │       ├── retrieval.py                  # RBAC Qdrant search, exact-code boost, CLIP, RRF & CrossEncoder rerank
│   │       ├── guardrails.py                 # Injection detection, RBAC check, citation validator, SHA-256 token
│   │       ├── mcp_client.py                 # Stdio MCP client with call-budget enforcement
│   │       ├── schemas.py                    # Strict Pydantic schemas (Citation, ProposedTicketAction, MaintiDocResponse)
│   │       ├── ingestion.py                  # SAN manual PDF parser (text, Markdown tables, FIG-01..05)
│   │       ├── router.py                     # /mantidoc/ask, /ask-stream, /approve-ticket, /ingest
│   │       ├── build_reranker_dataset.py     # Triplet dataset generator (train/val/test_eval)
│   │       ├── reranker_train.py             # Cross-Encoder CPU fine-tuning + MLflow logging
│   │       ├── test_suite.py                 # Automated MaintiDoc functional & security benchmark
│   │       └── prompts/                      # Versioned YAML prompts (answer_v1, visual_analysis_v1, ticket_draft_v1, evidence_check_v1)
│   ├── data/                                 # Local corpora, extracted images & reranker datasets (gitignored)
│   ├── models/                               # Fine-tuned Cross-Encoder weights (maintidoc-reranker-v1, gitignored)
│   ├── pyproject.toml                        # uv / Python project dependencies
│   ├── requirements.txt                      # Pip requirements
│   └── .env.example                          # Backend environment template
│
├── mcp_maintenance/                          # Standalone FastMCP server (stdio)
│   ├── server.py                             # Tools: get_equipment_history, get_open_tickets, create_ticket
│   ├── db/
│   │   └── init_db.py                        # Initializes SQLite maintenance.db (SAN-LAB-2000 seed data)
│   ├── pyproject.toml                        # MCP server dependencies (mcp[cli], pydantic)
│   └── uv.lock
│
├── frontend/                                 # Flutter 3 mobile application
│   ├── lib/
│   │   ├── main.dart                         # App entry point, dotenv & Supabase initialization, AuthGate
│   │   ├── supabase_config.dart              # Supabase URL & publishable key wrapper
│   │   └── screens/
│   │       ├── login_page.dart               # Supabase email/password sign-in
│   │       ├── register_page.dart            # Supabase sign-up
│   │       ├── home_page.dart                # Dashboard & drawer routing to EMSI, MaintiDoc & Qdrant Graph
│   │       ├── rag_chat_screen.dart          # EMSI multimodal chat with SSE streaming & image picker
│   │       ├── maintidoc_chat_screen.dart    # MaintiDoc chat, role selector, citations & HITL ticket approval
│   │       └── qdrant_visualizer_screen.dart # In-app WebView for Qdrant graph inspection
│   ├── assets/images/                        # App logo & avatar assets
│   ├── pubspec.yaml                          # Flutter dependencies
│   └── .env.example                          # Frontend environment template
│
├── docs/                                     # Documentation, reports & screenshots
│   ├── documentation_technique_emsi_rag.tex  # Academic LaTeX technical report
│   ├── Projet IA Générative Multi Modale V2.pdf # Project specification / report PDF
│   ├── tests-et-validation-multimodale-maintidoc.md # MLflow metrics & 8 validated test scenarios
│   ├── fiche-de-limites-maintidoc.md         # Prototype scope, safety guarantees & known limitations
│   └── screens/                              # EMSI, MaintiDoc & MLflow UI screenshots
│
├── notebooks/                                # R&D prototyping notebook
│   └── MaintiDoc_SAN_Qwen3_8_JSON_c.ipynb    # MaintiDoc SAN multimodal RAG experimentation notebook
│
├── docker-compose.yml                        # Qdrant vector database container (:6333 / :6334)
├── .gitignore                                # Root repository ignore rules
└── README.md                                 # Project overview & setup guide
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Mobile Frontend** | Flutter 3, Dart, `supabase_flutter`, `flutter_dotenv`, `http`, `flutter_markdown`, `image_picker`, `webview_flutter`, `flutter_inappwebview` |
| **Backend API** | Python 3.13+, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, AsyncIO |
| **Agent Orchestration** | LangGraph (`StateGraph`, `MemorySaver`), LangChain Core, LangChain Ollama |
| **MCP Tooling** | FastMCP (`mcp[cli]`), Stdio transport, SQLite (`maintenance.db`) |
| **Vector Database** | Qdrant (Dockerized, named vectors: `text` 1024d & `image` 512d) |
| **Embeddings & Reranking** | `BAAI/bge-m3` (Text), `clip-ViT-B-32` (Vision), `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (fine-tuned locally) |
| **Local LLM / VLM** | Ollama (`qwen3.5:4b`) |
| **MLOps & Experimentation** | MLflow (`MaintiDoc_Reranker_Finetuning`), PyTorch (CPU), Jupyter Notebook |
| **Authentication** | Supabase Auth (GoTrue / PostgreSQL) |
| **Documentation** | LaTeX (`documentation_technique_emsi_rag.tex`), Markdown reports |

---

## Prerequisites

- [Docker & Docker Compose](https://www.docker.com/)
- [Flutter SDK](https://docs.flutter.dev/get-started/install) (`>= 3.3.0`)
- [Python](https://www.python.org/) (`>= 3.13` recommended; `>= 3.10` minimum) and [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- [Ollama](https://ollama.ai/) installed and running locally
- A [Supabase](https://supabase.com/) project for authentication

---

## Installation & Quick Start

### 1. Launch Qdrant Vector Engine (Docker)

From the project root (`aitlahcen_app/`):

```bash
docker compose up -d
```

The Qdrant dashboard will be available at `http://localhost:6333/dashboard`.

---

### 2. Pull Local Models (Ollama)

```bash
ollama pull qwen3.5:4b
ollama pull bge-m3
```

---

### 3. Initialize the MCP Maintenance Database

```bash
cd mcp_maintenance
uv sync
uv run python db/init_db.py
```

This creates `mcp_maintenance/db/maintenance.db` with the `SAN-LAB-2000` equipment record, allowed RBAC groups (`tech_san,admin_maintenance`), and initial intervention history (`INC-104` to `INC-130`).

---

### 4. Backend Setup (FastAPI & Ingestion)

1. **Install dependencies and configure `.env`:**
   ```bash
   cd ../backend_rag
   uv sync
   # Or with venv + pip:
   # python -m venv .venv && pip install -r requirements.txt

   cp .env.example .env
   ```

2. **Ingest documents into Qdrant:**
   - Place EMSI PDFs (`Brochure-EMSI.pdf`, `Option-IIR.pdf`) in `backend_rag/data/` (or `data/emsi/` as configured) and run:
     ```bash
     uv run python src/emsi/ingestion.py
     ```
   - Place the MaintiDoc SAN manual (`Manuel_Maintenance_SAN_Projet_Integrateur.pdf`) in `backend_rag/data/mantidoc/manuals/` and run:
     ```bash
     uv run python -m src.mantidoc.ingestion
     ```

3. **Start the unified FastAPI server:**
   ```bash
   uv run uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - Swagger OpenAPI docs: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`

---

### 5. Optional: Reranker Dataset, Fine-Tuning & MLflow

To generate the 990-triplet dataset (`841` train / `149` val + isolated cross-family `test_eval.json`), fine-tune the multilingual Cross-Encoder on CPU, and inspect metrics in MLflow:

```bash
cd backend_rag
uv run python -m src.mantidoc.build_reranker_dataset
uv run python -m src.mantidoc.reranker_train
uv run mlflow ui
```

The fine-tuned model is saved to `backend_rag/models/maintidoc-reranker-v1/` and automatically picked up by `src/mantidoc/retrieval.py`.

---

### 6. Frontend Setup (Flutter)

```bash
cd ../frontend
flutter pub get
cp .env.example .env
```

Edit `frontend/.env`:

```env
# Android emulator: http://10.0.2.2:8000 | Physical device: http://<YOUR_LOCAL_IP>:8000
RAG_API_URL=http://10.0.2.2:8000
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_PUBLISHABLE_KEY=your_supabase_publishable_key
```

Run the app:

```bash
flutter run
```

---

## Testing, Benchmarks & MLflow Results

### Automated Suites
With the FastAPI server running on `:8000`:

```bash
cd backend_rag
# MaintiDoc functional, RBAC, prompt-injection & HITL suite
uv run python -m src.mantidoc.test_suite

# EMSI multimodal RAG evaluation suite
uv run python src/emsi/test_suite.py
```

### Cross-Encoder Reranker Evaluation (MLflow: `MaintiDoc_Reranker_Finetuning`)

| Configuration | Model | `nDCG@5` | `MRR@10` | Delta |
| :--- | :--- | :---: | :---: | :--- |
| **Baseline** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `0.8363` | `0.7833` | Reference |
| **Fine-tuned (2 epochs CPU)** | `models/maintidoc-reranker-v1` | **`0.9051`** | **`0.8750`** | **`+0.0688` nDCG@5 / `+0.0917` MRR@10** |

All 8 end-to-end validation scenarios (documentary retrieval, ambiguous LED refusal, MCP correlation, HITL SHA-256 ticket creation, RBAC denial, prompt-injection blocking, diagram analysis, and ambiguous image handling) are documented in [`docs/tests-et-validation-multimodale-maintidoc.md`](docs/tests-et-validation-multimodale-maintidoc.md).

---

## Documentation & Research Artifacts

- **Academic Technical Report (LaTeX)**: [`docs/documentation_technique_emsi_rag.tex`](docs/documentation_technique_emsi_rag.tex)
  ```bash
  cd docs
  pdflatex documentation_technique_emsi_rag.tex
  pdflatex documentation_technique_emsi_rag.tex
  ```
- **Project Specification PDF**: [`docs/Projet IA Générative Multi Modale V2.pdf`](docs/Projet%20IA%20Générative%20Multi%20Modale%20V2.pdf)
- **MaintiDoc Evaluation Report**: [`docs/tests-et-validation-multimodale-maintidoc.md`](docs/tests-et-validation-multimodale-maintidoc.md)
- **MaintiDoc Scope & Limitations Sheet**: [`docs/fiche-de-limites-maintidoc.md`](docs/fiche-de-limites-maintidoc.md)
- **Experimentation Notebook**: [`notebooks/MaintiDoc_SAN_Qwen3_8_JSON_c.ipynb`](notebooks/MaintiDoc_SAN_Qwen3_8_JSON_c.ipynb)

---

## Environment Configuration

### Backend (`backend_rag/.env`)

```env
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=bge-m3
LLM_MODEL=qwen3.5:4b
CLIP_IMAGE_MODEL=clip-ViT-B-32
CLIP_TEXT_MODEL=clip-ViT-B-32-multilingual-v1

QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION_NAME=emsi_multimodal_rag
MANTIDOC_COLLECTION_NAME=maintidoc_san_rag

RAG_K_NEIGHBORS=8
TEXT_SCORE_MIN=0.20
CLIP_IMG2IMG_MIN=0.52

# Optional overrides (defaults defined in src/core/config.py)
# MCP_MAINTENANCE_SCRIPT=../mcp_maintenance/server.py
# MCP_MAX_CALLS=3
# LLM_MAX_CALLS=6
# REQUEST_TIMEOUT_SEC=
# RERANKER_BASE_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
# RERANKER_OUTPUT_DIR=models/maintidoc-reranker-v1
# MLFLOW_EXPERIMENT_NAME=MaintiDoc_Reranker_Finetuning
```

### Frontend (`frontend/.env`)

```env
RAG_API_URL=http://10.0.2.2:8000
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_PUBLISHABLE_KEY=your_supabase_publishable_key
```

---

## API Reference

| Domain | Method | Endpoint | Description | Response |
| :--- | :--- | :--- | :--- | :--- |
| **System** | `GET` | `/health` | Service status, active collections & LLM model | JSON |
| **System** | `GET` | `/docs` | Interactive Swagger OpenAPI documentation | HTML |
| **EMSI** | `POST` | `/ask` | Multimodal RAG query (text + optional base64 image) | Stream (`text/plain`) |
| **EMSI** | `GET` | `/visualize` | Interactive Vis-Network graph of Qdrant collection | HTML |
| **EMSI** | `GET` | `/images/emsi/{filename}` | Serves extracted EMSI brochure images & pages | Image binary |
| **MaintiDoc** | `POST` | `/mantidoc/ask` | Full LangGraph execution returning structured JSON | JSON |
| **MaintiDoc** | `POST` | `/mantidoc/ask-stream` | Step-by-step SSE streaming + LangGraph HITL state save | `text/event-stream` |
| **MaintiDoc** | `POST` | `/mantidoc/approve-ticket` | Explicit human approval to create ticket via MCP | JSON |
| **MaintiDoc** | `POST` | `/mantidoc/ingest` | Triggers SAN manual ingestion into Qdrant | JSON |
| **MaintiDoc** | `GET` | `/images/mantidoc/{filename}` | Serves extracted SAN schematic figures (`FIG-01`..`05`) | Image binary |

---

## Safety & Scope Limitations

> **Educational Prototype Disclaimer**: MaintiDoc (`SAN-LAB 2000` / `SAN-MAN-001`) is an academic prototype built for documentary assistance and must **never** be used in real industrial production. It has no hardware control capability (no failover, zoning, LUN deletion, or disk replacement), and all write operations (maintenance ticket creation) strictly require explicit human approval verified via SHA-256 `approval_token`. See [`docs/fiche-de-limites-maintidoc.md`](docs/fiche-de-limites-maintidoc.md) for full details.

---

## Author

- **Achraf Ait Lahcen** — Student Engineer at EMSI (5DSIG2 / IIR)
