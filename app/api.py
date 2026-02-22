"""FastAPI backend for the PDF Research Assistant."""
import os
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from config import PDF_DIR, OPENAI_API_KEY
from app.vectorstore import get_vectorstore, ingest_pdf
from app.agents import OrchestratorAgent
from app.memory import HybridMemory

app = FastAPI(title="Agentic PDF Research Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (in prod, use proper session/dependency injection)
_orchestrator: Optional[OrchestratorAgent] = None
_vectorstore = None


def get_orchestrator() -> OrchestratorAgent:
    """Lazy-init orchestrator."""
    global _orchestrator, _vectorstore
    if _vectorstore is None:
        _vectorstore = get_vectorstore()
    if _orchestrator is None:
        smtp = {}
        if os.getenv("SMTP_USER"):
            smtp = {
                "host": os.getenv("SMTP_HOST", "smtp.gmail.com"),
                "port": int(os.getenv("SMTP_PORT", 587)),
                "user": os.getenv("SMTP_USER"),
                "password": os.getenv("SMTP_PASSWORD"),
                "starttls": True,
            }
        _orchestrator = OrchestratorAgent(_vectorstore, smtp_config=smtp, enable_tools=True)
    return _orchestrator


class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    session_id: str


@app.get("/health")
def health():
    """Health check."""
    return {"status": "ok"}


@app.post("/api/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Process a research query with RAG and optional tool use."""
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")
    session_id = request.session_id or str(uuid.uuid4())
    memory = HybridMemory(session_id)
    orchestrator = get_orchestrator()
    messages = memory.get_messages()[-10:]  # last 10 messages
    chat_history = [m for m in messages]
    answer = orchestrator.process(request.query, chat_history=chat_history)
    memory.add_message(HumanMessage(content=request.query))
    memory.add_message(AIMessage(content=answer))
    return QueryResponse(answer=answer, session_id=session_id)


@app.post("/api/ingest")
def ingest(file: UploadFile):
    """Upload and ingest a PDF into the vector store."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF file required")
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    path = PDF_DIR / file.filename
    with open(path, "wb") as f:
        f.write(file.file.read())
    try:
        count = ingest_pdf(path)
        return {"status": "ok", "chunks_added": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
