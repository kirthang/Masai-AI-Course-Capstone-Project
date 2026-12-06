"""Policy chunking, Chroma retrieval, and grounded-answer helpers for Part D."""

from __future__ import annotations

import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm


POLICY_DIR = Path(__file__).resolve().parent / "data" / "policies"
EMBEDDING_CACHE_DIR = Path(__file__).resolve().parent / ".chroma_cache"
FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Return overlapping character chunks without an overlap-only final chunk."""
    if size <= overlap or overlap < 0:
        raise ValueError("size must be greater than a non-negative overlap")
    chunks: list[str] = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks


def read_policy_texts() -> dict[str, str]:
    """Read all policy documents keyed by filename in deterministic order."""
    return {path.name: path.read_text(encoding="utf-8") for path in sorted(POLICY_DIR.glob("*.txt"))}


def build_policy_collection(size: int = 400, overlap: int = 60):
    """Build an in-memory cosine-distance Chroma collection from policy chunks."""
    client = chromadb.Client()
    embedder = embedding_functions.ONNXMiniLM_L6_V2()
    # Chroma defaults to a user-profile cache, which may be unavailable in a
    # sandboxed run. Keep the one-time public-model download in this ignored project cache.
    embedder.DOWNLOAD_PATH = str(EMBEDDING_CACHE_DIR)
    collection = client.get_or_create_collection(
        name=f"policy_chunks_{size}_{overlap}",
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, object]] = []
    chunk_counts: dict[str, int] = {}
    for source, text in read_policy_texts().items():
        pieces = chunk_text(text, size=size, overlap=overlap)
        chunk_counts[source] = len(pieces)
        for index, piece in enumerate(pieces):
            ids.append(f"{source}-{index}")
            documents.append(piece)
            metadatas.append({"source": source, "chunk": index})
    if collection.count() == 0:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection, chunk_counts


def retrieve(collection, query: str, k: int = 3) -> list[dict[str, object]]:
    """Retrieve top policy chunks and translate cosine distance to similarity."""
    result = collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    return [
        {
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": float(1 - distance),
            "text": document,
        }
        for document, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def format_context(results: list[dict[str, object]]) -> str:
    """Format retrieved chunks in the exact source-labelled layout used by prompts."""
    return "\n\n".join(f"[{item['source']}]\n{item['text']}" for item in results)


def answer_question(collection, question: str, threshold: float) -> tuple[str, list[dict[str, object]]]:
    """Answer only when the best similarity clears threshold, using retrieved context only."""
    results = retrieve(collection, question, k=3)
    if results[0]["similarity"] < threshold:
        return FALLBACK_ANSWER, results
    user = f"CONTEXT:\n{format_context(results)}\nQUESTION:\n{question}"
    system = (
        "POLICY ASSISTANT. Answer using only the context below and say it does not have enough "
        "information otherwise."
    )
    return call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}]), results


def normalise_text(text: str) -> str:
    """Normalise case and whitespace for policy-fact containment checks."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def contains_expected_fact(answer: str, expected_fact: str) -> bool:
    """Check whether an expected fact survives chunk-boundary line breaks in an answer."""
    return normalise_text(expected_fact) in normalise_text(answer)
