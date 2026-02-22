"""Smoke tests for the PDF Research Assistant."""
import pytest


def test_config():
    """Config loads without error."""
    from config import PROJECT_ROOT, CHUNK_SIZE, TOP_K_RETRIEVAL
    assert PROJECT_ROOT.exists()
    assert CHUNK_SIZE > 0
    assert TOP_K_RETRIEVAL > 0


def test_tools_arxiv():
    """arXiv search returns results or fails gracefully."""
    from app.tools import search_arxiv
    result = search_arxiv("transformer neural network", max_results=2)
    assert result
    # Success: contains paper info; or graceful failure when network unavailable
    ok = (
        "http" in result
        or "Authors:" in result
        or "No papers" in result
        or "arXiv search failed" in result
    )
    assert ok, f"Unexpected result: {result[:200]}"


@pytest.mark.skip(reason="Requires langchain, chromadb, sentence-transformers")
def test_vectorstore():
    """Vectorstore can be created."""
    from app.vectorstore import get_vectorstore, get_embeddings
    emb = get_embeddings()
    assert emb is not None
    vs = get_vectorstore()
    assert vs is not None


def test_api_health():
    """API health endpoint responds."""
    try:
        from fastapi.testclient import TestClient
        from app.api import app
        client = TestClient(app)
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}
    except ModuleNotFoundError as e:
        pytest.skip(f"Full deps not installed: {e}")


@pytest.mark.skip(reason="Requires langchain, chromadb")
def test_retriever_empty():
    """Retriever returns message when no docs."""
    from app.vectorstore import get_vectorstore
    from app.agents import RetrieverAgent
    vs = get_vectorstore()
    agent = RetrieverAgent(vs)
    result = agent.retrieve("test query", k=2)
    assert "No relevant" in result or len(result) > 0
