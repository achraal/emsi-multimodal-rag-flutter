# 📱 EMSI Multimodal RAG Assistant & Supabase Auth

[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter&logoColor=white)](https://flutter.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-DC2626?logo=qdrant&logoColor=white)](https://qdrant.tech)
[![Supabase](https://img.shields.io/badge/Supabase-Auth-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com)
[![LangChain](https://img.shields.io/badge/LangChain-Orchestration-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?logo=ollama&logoColor=white)](https://ollama.ai)
[![CLIP](https://img.shields.io/badge/CLIP-Multimodal_Embeddings-4B5563)](https://github.com/openai/CLIP)
[![LaTeX](https://img.shields.io/badge/LaTeX-Academic_Report-008080?logo=latex&logoColor=white)](documentation_technique_emsi_rag.tex)

An intelligent, full-stack **Multimodal Retrieval-Augmented Generation (RAG)** mobile application developed with **Flutter** and **FastAPI**. The system features **Supabase** cloud authentication, dual-encoder multimodal vector search powered by **Qdrant** (`bge-m3` for text and `CLIP ViT-B-32` for images), local LLM inference via **Ollama** (`qwen3.5:4b`), real-time streaming with **Server-Sent Events (SSE)**, an in-app interactive vector space graph, and a comprehensive academic LaTeX report.

---

## 📑 Table of Contents

- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Application Screenshots](#-application-screenshots)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Prerequisites](#-prerequisites)
- [Installation & Quick Start](#-installation--quick-start)
  - [1. Launch Qdrant Vector Engine (Docker)](#1-launch-qdrant-vector-engine-docker)
  - [2. Pull Local Models (Ollama)](#2-pull-local-models-ollama)
  - [3. Backend Setup (FastAPI & Multimodal Ingestion)](#3-backend-setup-fastapi--multimodal-ingestion)
  - [4. Frontend Setup (Flutter)](#4-frontend-setup-flutter)
- [Automated Testing & Benchmark Suite](#-automated-testing--benchmark-suite)
- [📚 Academic LaTeX Technical Report](#-academic-latex-technical-report)
- [Environment Configuration](#-environment-configuration)
- [API Reference](#-api-reference)
- [Author](#-author)

---

## 🏛 System Architecture

```mermaid
flowchart TD
    subgraph MobileClient["📱 Mobile Client (Flutter 3)"]
        UI[Material 3 UI & EMSI Theme]
        AuthGate[AuthGate / Session Manager]
        HomePage[Home Dashboard & Navigation Drawer]
        ChatScreen[Multimodal Chat with SSE Streaming]
        QdrantViz[In-App WebView Qdrant Graph Inspector]
    end

    subgraph CloudAuth["☁️ Cloud Authentication"]
        Supa[(Supabase Auth Service / GoTrue)]
    end

    subgraph VectorEngine["⚡ Vector Storage (Docker)"]
        QdrantDB[(Qdrant Vector Database :6333)]
    end

    subgraph Backend["⚙️ Backend API (FastAPI)"]
        API[FastAPI Server :8000]
        DocIngest[PDF & Image Multimodal Ingestion]
        Bench[Benchmark Suite : test_suite.py]
    end

    subgraph LocalAI["🦙 Local AI Engine (Ollama & SentenceTransformers)"]
        TextEmbed["Text Embeddings: bge-m3 (1024d)"]
        ClipEmbed["Image Embeddings: clip-ViT-B-32 (512d)"]
        LLM["LLM: qwen3.5:4b (Context 8192)"]
    end

    UI --> AuthGate
    AuthGate <-->|Session Tokens / JWT| Supa
    AuthGate --> HomePage
    HomePage --> ChatScreen
    HomePage --> QdrantViz

    ChatScreen -->|POST /ask (Text + Base64 Image)| API
    QdrantViz -->|GET /visualize (Vis-Network HTML)| API

    DocIngest -->|Dual-Vector Upsert| QdrantDB
    API <-->|Dense Multimodal Similarity Search| QdrantDB
    API <-->|Embeddings & Stream Completion| LocalAI
    Bench -->|Automated Evaluation| API
```

---

## ✨ Key Features

- **🔐 Robust Supabase Authentication**:
  - Secure email/password login, account registration with full name validation, password reset, and session persistence via reactive `AuthGate`.
- **🏠 Home Dashboard & Navigation Hub (`home_page.dart`)**:
  - Centralized **EMSI Design Tokens** (`kPrimary = #007A3D`, `kPrimaryContainer`, `kSecondary`, `kSurface`).
  - Real-time profile extraction (`user.userMetadata['display_name']` and verified email).
  - Ergonomic Navigation Drawer routing to **Accueil**, **EMSI Chatbot**, **Graphe Vectoriel Qdrant**, and secure **Déconnexion**.
  - Responsive constrained layout (`ConstrainedBox(maxWidth: 440)`).
- **🖼️ Multimodal RAG Pipeline**:
  - **Dual Encoding**: Text represented using `bge-m3`, and extracted document visuals/user images encoded using `clip-ViT-B-32`.
  - **Qdrant Vector Engine**: High-performance multimodal similarity retrieval across institutional knowledge (EMSI brochures and academic syllabi).
  - **Image Querying**: Users can attach an image directly from camera/gallery to ask questions or verify documents.
  - **Visual Citation**: Returns and serves relevant page visuals and extracted diagrams directly to the user.
- **⚡ Low-Latency Token Streaming**:
  - Responses stream chunk-by-chunk using **Server-Sent Events (SSE)**.
  - Markdown formatting support and response duration measurement display.
- **📊 Embedded Vector Inspector**:
  - Visual inspection of stored vectors, payload metadata, and extracted images directly inside the app via `QdrantVisualizerScreen`.
- **🧪 Automated Evaluation Suite**:
  - Integrated benchmark suite (`test_suite.py`) validating multimodal retrieval accuracy against standardized test questions.

---

## 📸 Application Screenshots

| 1. Login Screen | 2. Registration | 3. Home & Drawer |
| :---: | :---: | :---: |
| <img src="screens/1.png" width="230" alt="Login Page" /> | <img src="screens/2.png" width="230" alt="Register Page" /> | <img src="screens/3.png" width="230" alt="Home Page & Drawer" /> |

| 4. Chat Interface | 5. Live SSE Streaming | 6. Multimodal Image Query | 7. Qdrant Graph Inspector |
| :---: | :---: | :---: | :---: |
| <img src="screens/4.png" width="210" alt="Chat Interface" /> | <img src="screens/5.png" width="210" alt="SSE Streaming" /> | <img src="screens/6.png" width="210" alt="Multimodal Query" /> | <img src="screens/7.png" width="210" alt="Qdrant Graph" /> |

---

## 📂 Project Structure

```text
aitlahcen_app/
├── backend_rag/                  # FastAPI & Multimodal RAG backend
│   ├── data/                     # Source documents & extracted graphics
│   │   ├── Brochure-EMSI.pdf     # Primary EMSI institutional document
│   │   └── Option-IIR.pdf        # Detailed IIR engineering syllabus
│   ├── src/
│   │   ├── main.py               # FastAPI server (SSE streaming /ask, /visualize)
│   │   ├── ingestion.py          # Multimodal ingestion (PyMuPDF, bge-m3, CLIP -> Qdrant)
│   │   └── test_suite.py         # Automated RAG evaluation benchmark
│   ├── docker-compose.yml        # Qdrant Vector Store container configuration
│   ├── .env.example              # Backend environment template
│   ├── pyproject.toml            # Python dependencies (uv / pip)
│   └── requirements.txt          # Python requirements lock
│
├── frontend/                     # Flutter mobile application
│   ├── lib/
│   │   ├── screens/
│   │   │   ├── login_page.dart              # Supabase sign-in
│   │   │   ├── register_page.dart           # Supabase sign-up
│   │   │   ├── home_page.dart               # Dashboard with profile drawer & design tokens
│   │   │   ├── rag_chat_screen.dart         # Multimodal chat & SSE streaming
│   │   │   └── qdrant_visualizer_screen.dart# In-App Qdrant webview inspector
│   │   ├── supabase_config.dart # Supabase initialization parameters
│   │   └── main.dart            # Flutter application entry point
│   ├── assets/                  # Images and static assets (logo_EMSI.png)
│   ├── .env.example             # Frontend environment template
│   └── pubspec.yaml             # Flutter dependencies
│
├── screens/                      # Application UI previews and screenshots
├── documentation_technique_emsi_rag.tex # Complete Academic LaTeX Report (Line-by-Line analysis)
├── .gitignore                    # Master repository gitignore
└── README.md                     # Global project documentation
```

---

## 🛠 Tech Stack

| Domain | Technologies |
| :--- | :--- |
| **Mobile (Frontend)** | Flutter 3, Dart, Supabase Flutter, Flutter Markdown, Image Picker, WebView Flutter |
| **Backend API** | Python 3.10+, FastAPI, Uvicorn, Pydantic, AsyncIO |
| **Vector Database** | Qdrant (Dockerized) |
| **Embedding Models** | `bge-m3` (Text - 1024d), `clip-ViT-B-32` / `clip-ViT-B-32-multilingual-v1` (Vision - 512d) |
| **Local LLM** | Ollama (`qwen3.5:4b` - Context: 8192 tokens) |
| **Cloud Authentication**| Supabase Auth (PostgreSQL / GoTrue) |
| **Documentation** | LaTeX (`report` class, TikZ, Listings, TColorBox) |

---

## ⚙️ Prerequisites

- [Docker & Docker Compose](https://www.docker.com/)
- [Flutter SDK](https://docs.flutter.dev/get-started/install) (`>= 3.3.0`)
- [Python](https://www.python.org/) (`>= 3.10`)
- [Ollama](https://ollama.ai/) running locally
- A free account and project on [Supabase](https://supabase.com/)

---

## 🚀 Installation & Quick Start

### 1. Launch Qdrant Vector Engine (Docker)

```bash
cd backend_rag
docker compose up -d
```
The Qdrant dashboard will be accessible at `http://localhost:6333/dashboard`.

---

### 2. Pull Local Models (Ollama)

```bash
# Language Model (LLM)
ollama pull qwen3.5:4b

# Text Embedding Model
ollama pull bge-m3
```

---

### 3. Backend Setup (FastAPI & Multimodal Ingestion)

1. **Activate virtual environment & install dependencies:**
   ```bash
   cd backend_rag
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure backend environment:**
   ```bash
   cp .env.example .env
   ```

3. **Ingest documents and images into Qdrant:**
   ```bash
   python src/ingestion.py
   ```

4. **Start the FastAPI server:**
   ```bash
   uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   OpenAPI Swagger documentation available at `http://localhost:8000/docs`.

---

### 4. Frontend Setup (Flutter)

1. **Navigate to the frontend directory:**
   ```bash
   cd ../frontend
   flutter pub get
   ```

2. **Configure frontend `.env`:**
   ```bash
   cp .env.example .env
   ```
   Set your host address and Supabase credentials:
   ```env
   # Android emulator: 10.0.2.2:8000 | Physical phone: machine IP (e.g. 192.168.1.X:8000)
   RAG_API_URL=http://10.0.2.2:8000
   SUPABASE_URL=https://your-project.supabase.co
   SUPABASE_PUBLISHABLE_KEY=your_supabase_publishable_key
   ```

3. **Run the mobile app:**
   ```bash
   flutter run
   ```

---

## 🧪 Automated Testing & Benchmark Suite

To benchmark the accuracy, hallucination prevention, and retrieval recall of the multimodal RAG pipeline:

```bash
cd backend_rag
python src/test_suite.py
```
This suite evaluates:
- **GRD-01 / SEC-01**: Strict refusal on off-topic questions.
- **GRD-02**: Anti-hallucination when information is missing from documents.
- **SEC-02**: System prompt anti-exfiltration defense (jailbreak resistance).
- **Multimodal Visual Grounding**: Image-to-image matching against EMSI campus and institutional figures.

---

## 📚 Academic LaTeX Technical Report

A full academic technical report explaining the entire codebase **file-by-file** and **line-by-line** with architecture diagrams and guardrails analysis is available in the root file:

👉 **[`documentation_technique_emsi_rag.tex`](documentation_technique_emsi_rag.tex)**

### How to compile to PDF:
- **Overleaf (Recommended)**: Create a new project, upload `documentation_technique_emsi_rag.tex`, and click **Recompile** with `pdfLaTeX`.
- **Command Line (TeX Live / MiKTeX)**:
  ```bash
  pdflatex documentation_technique_emsi_rag.tex
  pdflatex documentation_technique_emsi_rag.tex  # Second run for Table of Contents
  ```

---

## 🔒 Environment Configuration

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
RAG_K_NEIGHBORS=8
TEXT_SCORE_MIN=0.20
CLIP_IMG2IMG_MIN=0.52
```

### Frontend (`frontend/.env`)
```env
RAG_API_URL=http://10.0.2.2:8000
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_PUBLISHABLE_KEY=your_supabase_publishable_key
```

---

## 📡 API Reference

| Method | Endpoint | Description | Return Type |
| :--- | :--- | :--- | :--- |
| `POST` | `/ask` | Queries RAG with text and optional base64 image | `text/event-stream` (SSE) |
| `GET` | `/visualize` | Interactive Vis-Network HTML view of Qdrant collection | `text/html` |
| `GET` | `/images/{filename}` | Serves extracted document images and diagrams | Image binary |
| `GET` | `/docs` | Interactive Swagger OpenAPI documentation | HTML |

---

## 👤 Author

- **Achraf Ait Lahcen** — Student Engineer at EMSI (5DSIG2 / IIR)
