"""ChromaDB vector store for PDF chunks."""
from pathlib import Path
from typing import Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from config import CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, PDF_DIR, DATA_DIR


def get_embeddings():
    """Create embedding model."""
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def load_and_split_pdf(pdf_path: Path) -> list:
    """Load PDF and split into chunks."""
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def get_vectorstore(
    collection_name: str = "pdf_chunks",
    persist_directory: Optional[Path] = None,
) -> Chroma:
    """Get or create Chroma vector store."""
    persist = str(persist_directory or CHROMA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=persist,
        collection_metadata={"hnsw:space": "cosine"},
    )


def ingest_pdf(pdf_path: Path, collection_name: str = "pdf_chunks") -> int:
    """Ingest a PDF into the vector store. Returns number of chunks added."""
    vectorstore = get_vectorstore(collection_name=collection_name)
    chunks = load_and_split_pdf(pdf_path)
    vectorstore.add_documents(chunks)
    return len(chunks)
