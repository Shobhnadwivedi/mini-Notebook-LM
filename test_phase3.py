"""test_phase3.py — build the index from a file, then run a query end-to-end."""
import sys
from extract import load_document
from chunker import chunk_records
from embedder import embed_passages, embed_query
from vectorstore import add_chunks, query, reset

if len(sys.argv) < 2:
    print("Usage: python test_phase3.py <path-to-file> [question]")
    sys.exit(1)

path = sys.argv[1]
question = sys.argv[2] if len(sys.argv) > 2 else "What is this document about?"

# 1. Ingest (Phase 2)
records = load_document(path)
chunks = chunk_records(records)
print(f"{len(chunks)} chunks from {path}")

# 2. Embed + store (Phase 3)
reset()                                        # clean slate for the test
vectors = embed_passages([c["text"] for c in chunks])
add_chunks(chunks, vectors)
print(f"Indexed {len(vectors)} vectors (dim = {len(vectors[0])})")

# 3. Retrieve wide (bi-encoder), then rerank narrow (cross-encoder)
from reranker import rerank

raw_hits = query(embed_query(question), top_k=20)   # cast a wide net
hits = rerank(question, raw_hits, top_n=5)          # precision pass

print(f"\nQuery: {question}\n" + "=" * 60)
for i, h in enumerate(hits, 1):
    print(f"[{i}] rerank={h['rerank_score']:.2f}  sim={h['similarity']}  "
          f"{h['source']} p{h['page']}")
    print(f"    {h['text'][:150]}...\n")
