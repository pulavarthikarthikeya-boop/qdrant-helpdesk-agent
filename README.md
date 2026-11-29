# Qdrant Help-desk Agent

An end-to-end customer-support RAG help-desk agent built with **FastAPI**, **Qdrant**, **FastEmbed**, **Pytest**, and plain **HTML/CSS/JavaScript**.

## Project Objective

Build a reliable AI help-desk agent that searches its knowledge base in Qdrant, detects weak retrieval results, rewrites noisy queries once to retry retrieval, generates cited answers grounded in retrieved context (or via optional local Ollama), and honestly abstains when evidence is unavailable.

## Implemented Capabilities

- **Qdrant Vector Search (`local` or `cloud`):** Persistent local Qdrant storage (`.qdrant_storage`) by default or Qdrant Cloud via `QDRANT_URL` + `QDRANT_API_KEY`, using `query_points` with cosine similarity and startup schema validation.
- **FastEmbed Vectorization:** Uses `BAAI/bge-small-en-v1.5` (`dim=384`) with configurable `FASTEMBED_CACHE_DIR` persistence.
- **Idempotent Ingestion:** Loads `data/knowledge_base.json`, validates records, chunks long documents deterministically, and upserts with UUIDv5 point IDs on startup or via `POST /api/knowledge/reingest`.
- **Weak-Result Detection & Bounded Retry:** Classifies searches as `grounded`, `weak`, or `abstained`; simplifies conversational noise for at most one retry (max 2 attempts) and keeps Attempt 2 only when scores or status genuinely improve.
- **Grounded Answers & Honest Abstention:** Deterministic cited extractive answering out of the box, optional local Ollama synthesis (`OLLAMA_ENABLED=true`) with automatic fallback, and explicit abstention when supporting evidence is missing.
- **Centralized Error Handling & Browser UI:** Standardized `{"error": {"code", "message"}}` JSON errors without tracebacks or secret leakage, plus an interactive browser UI served at `/`.

## Technology Stack

- Python 3.12
- FastAPI & Uvicorn
- Qdrant (`qdrant-client`)
- FastEmbed (`BAAI/bge-small-en-v1.5`)
- Pydantic Settings & HTTPX
- Pytest
- HTML, CSS and JavaScript

## Windows PowerShell Launch

1. **Create the virtual environment**
   ```powershell
   py -3.12 -m venv .venv
   ```

2. **Activate the virtual environment**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   python -m pip install -r requirements.txt
   ```

4. **Create a local `.env` file (optional)**
   ```powershell
   Copy-Item .env.example .env
   ```

5. **Run the automated test suite**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

6. **Start the FastAPI application**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   > **Note (Windows file locks & first run):** Avoid `--reload` on Windows because uvicorn reloader subprocesses can contend over `.qdrant_storage`'s exclusive file lock. On first launch in a fresh environment, FastEmbed downloads `BAAI/bge-small-en-v1.5` (~67 MB), so wait briefly for `GET /ready` to report `200` before chatting.

7. **Open in your browser**
   - Web UI: `http://127.0.0.1:8000/`
   - OpenAPI Docs: `http://127.0.0.1:8000/docs`
   - Liveness / Readiness: `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/ready`

## Docker Compose Launch

Run the full application in a container with persistent named volumes for local Qdrant storage (`qdrant_data`) and FastEmbed model cache (`fastembed_cache`):

```powershell
docker compose up --build
```

Then open `http://127.0.0.1:8000/`. No `.env` file is required for default local mode; if present, `.env` is loaded automatically.

## Optional Local Ollama Configuration

By default, `OLLAMA_ENABLED=false` and the application uses its built-in deterministic extractive answer engine. To enable local Ollama answer synthesis (with automatic extractive fallback if Ollama is unreachable):

```env
OLLAMA_ENABLED=true
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2
OLLAMA_TIMEOUT_SECONDS=15.0
```
When running inside Docker Compose and connecting to Ollama on the host machine, set `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

## Environment Variables (`app/core/config.py`)

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `qdrant-helpdesk-agent` | Service identifier returned by `/health` |
| `APP_TITLE` | `Qdrant Help-desk Agent` | FastAPI / OpenAPI title |
| `APP_DESCRIPTION` | *(help-desk summary)* | FastAPI / OpenAPI description |
| `APP_VERSION` | `0.1.0` | Application version |
| `ENVIRONMENT` | `development` | `development`, `testing`, `staging`, or `production` |
| `QDRANT_MODE` | `local` | `local` (embedded persistent) or `cloud` |
| `QDRANT_STORAGE_PATH` | `.qdrant_storage` | Local persistent Qdrant directory |
| `QDRANT_COLLECTION_NAME` | `helpdesk_notes` | Target Qdrant collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed model identifier |
| `FASTEMBED_CACHE_DIR` | *(unset)* | Optional FastEmbed model cache directory |
| `KNOWLEDGE_BASE_PATH` | `data/knowledge_base.json` | Knowledge-base JSON path |
| `RETRIEVAL_TOP_K` | `5` | Max results fetched per Qdrant query |
| `RETRIEVAL_RELEVANCE_THRESHOLD` | `0.70` | Minimum cosine score for `grounded` status |
| `RETRIEVAL_WEAK_THRESHOLD` | `0.58` | Minimum cosine score for `weak` status |
| `MAX_RETRIEVAL_ATTEMPTS` | `2` | Bounded retrieval attempts (`1` or `2`) |
| `CHUNK_SIZE` | `1500` | Max characters per chunk for long KB entries |
| `CHUNK_OVERLAP` | `150` | Character overlap between consecutive chunks |
| `QDRANT_URL` | *(unset)* | Required HTTP(S) URL when `QDRANT_MODE=cloud` |
| `QDRANT_API_KEY` | *(unset)* | Required masked secret when `QDRANT_MODE=cloud` |
| `OLLAMA_ENABLED` | `false` | Enable optional local Ollama answer synthesis |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama HTTP(S) base URL |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `15.0` | Request timeout for Ollama API calls |

## Windows Local Qdrant Lock Troubleshooting

Embedded `QdrantClient(path=...)` acquires an exclusive OS lock on `.qdrant_storage` while active.
- Stop any existing Uvicorn process cleanly (`Ctrl+C`) before launching another instance or running scripts against `.qdrant_storage`.
- Never run `uvicorn --reload` against local `.qdrant_storage` on Windows.
- Automated tests (`pytest`) run completely in-memory or in `tmp_path` and never touch `.qdrant_storage`.
