"""Streamlit frontend for the Agentic PDF Research Assistant."""
import time
import uuid

import httpx
import streamlit as st

API_BASE = "http://localhost:8000"


def get_session_id() -> str:
    """Get or create session ID."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    return st.session_state.session_id


def main():
    st.set_page_config(page_title="Agentic PDF Research Assistant", page_icon="📚", layout="wide")
    st.title("📚 Agentic PDF Research Assistant")
    st.caption("Multi-agent RAG system: Orchestrator → Retriever → Summarizer")

    # Sidebar: PDF upload
    with st.sidebar:
        st.header("📄 PDF Ingest")
        uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
        if uploaded and st.button("Add to knowledge base"):
            with st.spinner("Ingesting PDF..."):
                try:
                    with httpx.Client() as client:
                        r = client.post(
                            f"{API_BASE}/api/ingest",
                            files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                            timeout=60.0,
                        )
                        r.raise_for_status()
                        data = r.json()
                        st.success(f"Added {data['chunks_added']} chunks to the vector store.")
                except httpx.ConnectError:
                    st.error("Could not connect to API. Is the backend running? (`uvicorn app.api:app`)")
                except Exception as e:
                    st.error(str(e))

    # Chat
    session_id = get_session_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about your PDFs, search arXiv, add citations, or email summaries..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                start = time.perf_counter()
                try:
                    with httpx.Client() as client:
                        r = client.post(
                            f"{API_BASE}/api/query",
                            json={"query": prompt, "session_id": session_id},
                            timeout=120.0,
                        )
                        r.raise_for_status()
                        data = r.json()
                        answer = data["answer"]
                except httpx.ConnectError:
                    answer = "Could not connect to the API. Make sure the FastAPI backend is running."
                except Exception as e:
                    answer = str(e)

                elapsed = time.perf_counter() - start
                st.markdown(answer)
                st.caption(f"⏱️ {elapsed:.2f}s")

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
