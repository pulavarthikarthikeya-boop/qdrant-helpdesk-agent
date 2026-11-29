# Qdrant Help-desk Agent

An intelligent customer-support agent powered by Qdrant and Retrieval-Augmented Generation (RAG).

## Project Objective

Build a reliable AI help-desk agent that searches its knowledge base, improves weak searches and generates accurate answers grounded in retrieved information.

## Core Features (Target Architecture)

- Semantic search over customer-support knowledge.
- Intelligent query refinement when retrieval is weak.
- Automatic retry with improved search queries.
- Context-grounded AI responses.
- Honest fallback when information is unavailable.

## Technology Stack

- Python 3.12
- FastAPI
- Qdrant (`qdrant-client`)
- FastEmbed
- Pydantic Settings
- Pytest & HTTPX
- Uvicorn
- HTML, CSS and JavaScript (planned frontend milestone)

## Windows PowerShell Quick Start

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

4. **Create a local environment file**
   ```powershell
   Copy-Item .env.example .env
   ```

5. **Run automated tests**
   ```powershell
   python -m pytest -q
   ```

6. **Start the FastAPI server**
   ```powershell
   python -m uvicorn app.main:app --reload
   ```
   Once running, inspect the health endpoint at `http://127.0.0.1:8000/health` or interactive API docs at `http://127.0.0.1:8000/docs`.

## Project Status

- **Milestone C01 (Backend Foundation — Complete):** FastAPI application factory, typed Pydantic Settings configuration, `GET /health` liveness endpoint, synthetic sample knowledge-base dataset (`data/knowledge_base.json`), and automated test suite.
- **Upcoming Milestones:** Qdrant ingestion, semantic retrieval, intelligent query refinement/retries, grounded answer generation, and frontend UI are not implemented yet and belong to upcoming milestones.
