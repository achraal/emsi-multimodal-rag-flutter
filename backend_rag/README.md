# Backend API — EMSI Multimodal RAG & MaintiDoc Agentic SAN

This directory contains the unified **FastAPI (`v2.0.0`)** backend powering both domain-isolated assistants in the **AitLahcen Multimodal RAG & Agentic Maintenance Platform**.

## Architecture & Modules

- **`src/main.py`**: Unified FastAPI application with `lifespan` initialization, CORS middleware, static image mounts (`/images/emsi`, `/images/mantidoc`), `/health`, and isolated domain routers.
- **`src/core/`**:
  - `config.py`: Centralized Pydantic `Settings` loaded from `backend_rag/.env`.
  - `engines.py`: `@lru_cache` singletons shared across domains (`QdrantClient`, `BAAI/bge-m3` text embedder, and `clip-ViT-B-32` vision encoder).
- **`src/emsi/` (EMSI Institutional Assistant)**:
  - `ingestion.py`: PyMuPDF extraction of PDF pages, embedded photos, and external images into Qdrant (`emsi_multimodal_rag`).
  - `router.py`: `POST /ask` (streaming response with CLIP image-to-image & BGE-M3 text retrieval + prompt-injection guardrails) and `GET /visualize` (interactive Vis-Network Qdrant graph).
  - `test_suite.py`: Automated evaluation benchmark (`test_suite_rag_multimodal.json`).
- **`src/mantidoc/` (MaintiDoc Agentic SAN Assistant)**:
  - `graph.py` & `nodes.py`: **LangGraph** stateful workflow (`verify_access` -> `analyze_visual` -> `retrieve_evidence` -> `consult_mcp` -> `generate_and_verify`) with `MemorySaver` checkpointer for HITL.
  - `retrieval.py`: Mandatory Qdrant RBAC filtering (`access_groups`, `equipment_family`), exact alarm-code lexical boost, conditional CLIP visual search, **Reciprocal Rank Fusion (RRF)**, and Cross-Encoder reranking (`maintidoc-reranker-v1` or `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).
  - `guardrails.py` & `schemas.py`: Prompt-injection detection, RBAC enforcement, deterministic citation verification (`validate_citations()`), SHA-256 `approval_token`, and strict Pydantic contracts.
  - `mcp_client.py`: Async `stdio` client connecting to `../mcp_maintenance/server.py` with call-budget enforcement.
  - `router.py`: `POST /mantidoc/ask`, `POST /mantidoc/ask-stream` (SSE), `POST /mantidoc/approve-ticket`, and `POST /mantidoc/ingest`.
  - `build_reranker_dataset.py` & `reranker_train.py`: Generates 990 triplets (`train` / `val` + cross-family `test_eval.json`) and fine-tunes the Cross-Encoder on CPU with **MLflow** tracking (`nDCG@5`, `MRR@10`).
  - `test_suite.py`: Automated functional, RBAC, prompt-injection, and HITL benchmark.

## Quick Commands

```bash
# Install dependencies
uv sync

# Ingest EMSI brochures & MaintiDoc SAN manual
uv run python src/emsi/ingestion.py
uv run python -m src.mantidoc.ingestion

# Start FastAPI server
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Run MaintiDoc benchmark
uv run python -m src.mantidoc.test_suite
```

For full setup instructions (Docker Qdrant, Ollama models, MCP database, and environment variables), see the [root README](../README.md).
