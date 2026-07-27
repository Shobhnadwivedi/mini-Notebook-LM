"""
rag.py — The full RAG query pipeline, tying every phase together.

    question
      -> embed (bi-encoder)          [Phase 3]
      -> vector search, top 20       [Phase 3]
      -> rerank -> top 5             [cross-encoder]
      -> RELEVANCE GATE              <-- refuses on total misses
      -> grounded generation         [Phase 4]
      -> answer + citations

Two independent anti-hallucination layers:
  Layer 1 (retrieval gate): if even the BEST reranked chunk is weak,
      refuse before we ever call the LLM.
  Layer 2 (generation): the LLM is instructed to refuse if the specific
      answer isn't present, even when chunks are topically related.
"""

from embedder import embed_query
from vectorstore import query
from reranker import rerank
from generator import generate_answer, REFUSAL

RETRIEVE_K = 20            # wide net for the bi-encoder
CONTEXT_K = 5             # chunks passed to the LLM after reranking
RELEVANCE_THRESHOLD = 0.30  # min reranker score to attempt an answer (tune per corpus)


def answer_question(question: str, length: str = "standard") -> dict:
    # --- Retrieve + rerank ---
    raw_hits = query(embed_query(question), top_k=RETRIEVE_K)
    if not raw_hits:
        return {"answer": "No documents have been indexed yet.",
                "sources": [], "chunks": [], "refused": True}

    hits = rerank(question, raw_hits, top_n=CONTEXT_K)
    top_score = hits[0]["rerank_score"]

    # --- Layer 1: retrieval gate ---
    if top_score < RELEVANCE_THRESHOLD:
        return {"answer": REFUSAL, "sources": [], "chunks": hits, "refused": True}

    # --- Generate ---
    answer = generate_answer(question, hits, length=length)

    # --- Layer 2: model chose to refuse ---
    refused = answer.strip().startswith(REFUSAL[:20])
    sources = [] if refused else [
        {"n": i, "source": h["source"], "page": h["page"],
         "score": round(h["rerank_score"], 3)}
        for i, h in enumerate(hits, start=1)
    ]

    return {"answer": answer, "sources": sources, "chunks": hits, "refused": refused}
