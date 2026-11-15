# 📱 EMSI Multimodal RAG Assistant & Supabase Auth

[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter&logoColor=white)](https://flutter.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-DC2626?logo=qdrant&logoColor=white)](https://qdrant.tech)
[![Supabase](https://img.shields.io/badge/Supabase-Auth-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com)
[![LangChain](https://img.shields.io/badge/LangChain-Orchestration-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?logo=ollama&logoColor=white)](https://ollama.ai)
[![CLIP](https://img.shields.io/badge/CLIP-Multimodal_Embeddings-4B5563)](https://github.com/openai/CLIP)

An intelligent, full-stack **Multimodal Retrieval-Augmented Generation (RAG)** mobile application developed with **Flutter** and **FastAPI**. The system features **Supabase** authentication, dual-encoder multimodal vector search powered by **Qdrant** (`bge-m3` for text and `CLIP` for images), local LLM inference via **Ollama** (`qwen3.5:4b`), and real-time streaming with **Server-Sent Events (SSE)**.

---

## 📑 Table of Contents

- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Screenshots](#-screenshots)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Prerequisites](#-prerequisites)
- [Installation & Quick Start](#-installation--quick-start)
  - [1. Launch Qdrant (Docker)](#1-launch-qdrant-docker)
  - [2. Pull Local Models (Ollama)](#2-pull-local-models-ollama)
  - [3. Backend Setup (FastAPI & Ingestion)](#3-backend-setup-fastapi--ingestion)
  - [4. Frontend Setup (Flutter)](#4-frontend-setup-flutter)
- [Automated Testing Suite](#-automated-testing-suite)
- [Environment Configuration](#-environment-configuration)
- [API Reference](#-api-reference)
- [Author](#-author)

---

## 🏛 System Architecture

```mermaid
flowchart TD
    subgraph MobileClient["📱 Mobile Client (Flutter)"]
        UI[Material 3 UI & Drawer]
        AuthGate[AuthGate / Session Manager]
        ChatScreen[Multimodal Chat with SSE Streaming]
        QdrantViz[In-App WebView Qdrant Inspector]
    end

    subgraph CloudAuth["☁️ Cloud Authentication"]
        Supa[(Supabase Auth Service)]
    end

    subgraph VectorEngine["⚡ Vector Storage (Docker)"]
        QdrantDB[(Qdrant Vector Database :6333)]
    end

    subgraph Backend["⚙️ Backend API (FastAPI)"]
        API[FastAPI Server :8000]
        DocIngest[PDF & Image Ingestion Pipeline]
    end

    subgraph LocalAI["🦙 Local AI Engine (Ollama & SentenceTransformers)"]
        TextEmbed["Text Embeddings: bge-m3"]
        ClipEmbed["Image Embeddings: clip-ViT-B-32"]
        LLM["LLM: qwen3.5:4b"]
    end

    UI --> AuthGate
    AuthGate <-->|Session Tokens| Supa
    ChatScreen -->|POST /ask (Text + Base64 Image)| API
    QdrantViz -->|GET /visualize| API

    DocIngest -->|Vector Upsert| QdrantDB
    API <-->|Dense Multimodal Similarity Search| QdrantDB
    API <-->|Embeddings & Generation| LocalAI
```

---

## ✨ Key Features

- **🔐 Robust Supabase Authentication**:
  - Secure email/password login, account registration, password reset, and session persistence via reactive `AuthGate`.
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

## 📸 Screenshots

| Login & Register | Navigation & Home | Multimodal Chat |
| :---: | :---: | :---: |
| <img src="screens/1.png" width="220" /> | <img src="screens/3.png" width="220" /> | <img src="screens/4.png" width="220" /> |

| Real-Time Streaming | Image Grounding | Qdrant Inspector |
| :---: | :---: | :---: |
| <img src="screens/5.png" width="220" /> | <img src="screens/6.png" width="220" /> | <img src="screens/7.png" width="220" /> |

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
│   │   │   ├── home_page.dart               # Dashboard with profile drawer
│   │   │   ├── rag_chat_screen.dart         # Multimodal chat & SSE streaming
│   │   │   └── qdrant_visualizer_screen.dart# In-App Qdrant webview inspector
│   │   ├── supabase_config.dart # Supabase initialization parameters
│   │   └── main.dart            # Flutter application entry point
│   ├── assets/                  # Images and static assets
│   ├── .env.example             # Frontend environment template
│   └── pubspec.yaml             # Flutter dependencies
│
├── screens/                      # Application UI previews and screenshots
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
| **Embedding Models** | `bge-m3` (Text), `clip-ViT-B-32` / `clip-ViT-B-32-multilingual-v1` (Images & Multimodal) |
| **Local LLM** | Ollama (`qwen3.5:4b`) |
| **Cloud Authentication**| Supabase Auth (PostgreSQL / GoTrue) |

---

## ⚙️ Prerequisites

- [Docker & Docker Compose](https://www.docker.com/)
- [Flutter SDK](https://docs.flutter.dev/get-started/install) (`>= 3.3.0`)
- [Python](https://www.python.org/) (`>= 3.10`)
- [Ollama](https://ollama.ai/) running locally
- A free account and project on [Supabase](https://supabase.com/)

---

## 🚀 Installation & Quick Start

### 1. Launch Qdrant (Docker)

```bash
cd backend_rag
docker compose up -d
```
The Qdrant dashboard will be accessible at `http://localhost:6333/dashboard`.

---

### 2. Pull Local Models (Ollama)

```bash
# Language Model
ollama pull qwen3.5:4b

# Text Embedding Model
ollama pull bge-m3
```

---

### 3. Backend Setup (FastAPI & Ingestion)

1. **Activate virtual environment & install requirements:**
   ```bash
   cd backend_rag
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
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
   OpenAPI documentation available at `http://localhost:8000/docs`.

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

## 🧪 Automated Testing Suite

To benchmark the accuracy and retrieval recall of the multimodal RAG pipeline:

```bash
cd backend_rag
python src/test_suite.py
```
This tests both text-to-text queries and image grounding against ground truth questions.

---

## 📡 API Reference

| Method | Endpoint | Description | Return Type |
| :--- | :--- | :--- | :--- |
| `POST` | `/ask` | Queries RAG with text and optional base64 image | `text/event-stream` (SSE) |
| `GET` | `/visualize` | Web view of Qdrant collection vectors and payloads | `text/html` |
| `GET` | `/images/{filename}` | Serves extracted document images and diagrams | Image binary |
| `GET` | `/docs` | Interactive Swagger API docs | HTML |

---

## 👤 Author

- **Achraf Ait Lahcen** — Student Engineer at EMSI (5DSIG2)
