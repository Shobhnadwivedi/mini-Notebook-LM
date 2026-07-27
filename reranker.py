"""
reranker.py — Cross-encoder reranking for retrieval precision.

The bi-encoder (embedder) is fast but coarse: it embeds query and passage
SEPARATELY, so it only approximates relevance. The cross-encoder reads the
query and ONE passage TOGETHER and scores how well the passage answers the
query — far more accurate, but too slow to run over the whole corpus.

Pattern: bi-encoder retrieves ~20 candidates -> cross-encoder re-scores them
-> keep the best few. Best of both worlds: recall+speed, then precision.
"""

from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-base"

_model = None  # loaded once, lazily


def get_reranker() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(question: str, hits: list[dict], top_n: int = 5) -> list[dict]:
    """Re-score retrieved hits against the question, return the best top_n."""
    if not hits:
        return []
    # Build (query, passage) pairs — the cross-encoder scores each jointly.
    pairs = [(question, h["text"]) for h in hits]
    scores = get_reranker().predict(pairs)
    for hit, score in zip(hits, scores):
        hit["rerank_score"] = float(score)
    # Sort by the new, more accurate score (higher = more relevant).
    reranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
    return reranked[:top_n]
