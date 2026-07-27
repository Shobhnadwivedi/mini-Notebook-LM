"""
embedder.py — Turn text into dense semantic vectors (embeddings).

Model: BAAI/bge-small-en-v1.5 (local sentence-transformer)
  - runs offline on CPU, free, ~130 MB, 384-dimensional vectors
  - strong retrieval quality for its size

Key detail: this is an ASYMMETRIC retrieval model. A short question and
the passage that ANSWERS it don't look alike on the surface, so queries
get a special instruction prefix that pushes them toward answer-passages
in vector space. We bake that into the wrapper so it can't be forgotten.
"""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_model = None  # loaded once, lazily — loading the model is the slow part


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed document chunks (NO instruction prefix)."""
    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,   # unit-length vectors -> cosine similarity
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a user question (WITH the retrieval instruction prefix)."""
    vector = get_model().encode(
        QUERY_INSTRUCTION + text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()
