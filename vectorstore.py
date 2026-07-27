"""
vectorstore.py — Persistent vector database (ChromaDB) for our chunks.

Per chunk we store:
  - embedding vector    -> what we search over
  - chunk text          -> fed to the LLM later
  - metadata source+page-> citations
  - a stable id         -> no duplicates, allows re-indexing

Collection is configured for COSINE distance to match our normalized vectors.
"""

import chromadb

DB_PATH = "chroma_db"           # persisted to disk (git-ignored)
COLLECTION_NAME = "documents"


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},   # cosine distance for retrieval
    )


def add_chunks(chunks: list[dict], embeddings: list[list[float]]) -> None:
    get_collection().add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )


def query(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    res = get_collection().query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    hits = []
    for text, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        # Chroma returns cosine DISTANCE (0 = identical). Convert to a
        # similarity score where higher = more relevant (typically 0..1).
        hits.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "similarity": round(1.0 - dist, 3),
        })
    return hits


def reset() -> None:
    """Delete the collection (used to re-index from scratch)."""
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
