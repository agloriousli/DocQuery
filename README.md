# DocQuery

Agentic PDF Research Assistant — a multi-agent RAG system for PDF research.

A multi-agent RAG system for PDF research: an **Orchestrator Agent** decomposes queries, a **Retriever Agent** fetches relevant chunks from a ChromaDB vector store, and a **Summarizer Agent** synthesizes answers. Built with LangChain and Streamlit, deployed with FastAPI and Docker.

## Features

- **Multi-agent architecture**: Orchestrator → Retriever → Summarizer
- **Hybrid memory**: ChromaDB (semantic search) + Redis (short-term conversational context)
- **Tool-calling layer**:
  - Email research summaries
  - Add citations to BibTeX
  - Search arXiv for related papers
- **Docker deployment** with sub-2s retrieval-augmented response times

## Quick Start

### Prerequisites

- Python 3.11+
- Redis (for conversational memory)
- OpenAI API key

### Setup

```bash
cp .env.example .env
# Edit .env with OPENAI_API_KEY and REDIS_URL

pip install -r requirements.txt
```

### Run with Docker

```bash
docker-compose up
# API: http://localhost:8000
# Streamlit: run separately (see below)
```

### Run locally

1. Start Redis:
   ```bash
   redis-server
   ```

2. Start the API:
   ```bash
   uvicorn app.api:app --reload --port 8000
   ```

3. Start Streamlit:
   ```bash
   streamlit run streamlit_app.py
   ```

4. Upload a PDF in the sidebar, then ask questions in the chat.

## Project Structure

```
pdf-research/
├── app/
│   ├── __init__.py
│   ├── api.py         # FastAPI backend
│   ├── agents.py      # Orchestrator, Retriever, Summarizer
│   ├── memory.py      # ChromaDB + Redis hybrid memory
│   ├── tools.py       # Email, BibTeX, arXiv tools
│   └── vectorstore.py # ChromaDB RAG pipeline
├── config.py
├── streamlit_app.py
├── main.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── data/
    ├── pdfs/          # Uploaded PDFs
    ├── chroma/        # Vector store
    └── references.bib # BibTeX citations
```

## API Endpoints

- `GET /health` - Health check
- `POST /api/query` - Research query (JSON: `{ "query": "...", "session_id": "..." }`)
- `POST /api/ingest` - Upload PDF (multipart form)

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Required for LLM |
| `REDIS_URL` | Redis URL for memory (default: redis://localhost:6379/0) |
| `SMTP_*` | Optional, for email summary tool |
