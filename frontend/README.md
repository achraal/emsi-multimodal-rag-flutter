# Mobile Frontend — Flutter 3 & Supabase Auth

This directory contains the **Flutter 3** cross-platform client for the **AitLahcen Multimodal RAG & Agentic Maintenance Platform**.

## Features & Screens (`lib/`)

- **`main.dart` & `supabase_config.dart`**: Loads `.env` via `flutter_dotenv`, initializes `Supabase`, and manages reactive session routing with `AuthGate`.
- **`screens/login_page.dart` & `screens/register_page.dart`**: Email/password authentication and registration with user metadata via Supabase Auth.
- **`screens/home_page.dart`**: Material 3 dashboard and navigation drawer routing to **EMSI Chatbot**, **MaintiDoc Assistant (SAN-LAB 2000)**, **Qdrant Vector Graph**, and **Sign Out**.
- **`screens/rag_chat_screen.dart`**: Multimodal EMSI RAG chat with real-time token streaming, Markdown rendering, camera/gallery image picker, and visual citation previews.
- **`screens/maintidoc_chat_screen.dart`**: Agentic SAN maintenance chat with SSE step/token streaming, RBAC role selector (`tech_san` / `visiteur_externe`), verified citation chips, ambiguity handling, and **Human-in-the-Loop (HITL)** ticket approval cards (`POST /mantidoc/approve-ticket`).
- **`screens/qdrant_visualizer_screen.dart`**: Embedded WebView displaying the interactive Vis-Network Qdrant collection graph (`/visualize`).

## Quick Setup

```bash
flutter pub get
cp .env.example .env
# Edit .env with RAG_API_URL, SUPABASE_URL, and SUPABASE_PUBLISHABLE_KEY
flutter run
```

For full architecture and backend setup instructions, see the [root README](../README.md).
