"""test_phase4.py — index a file, then ask a grounded question end-to-end."""
import sys
from extract import load_document
from chunker import chunk_records
from embedder import embed_passages
from vectorstore import add_chunks, reset
from rag import answer_question

if len(sys.argv) < 3:
    print("Usage: python test_phase4.py <file> \"<question>\" [concise|standard|detailed]")
    sys.exit(1)

path, question = sys.argv[1], sys.argv[2]
length = sys.argv[3] if len(sys.argv) > 3 else "standard"

# Index (Phases 2–3)
records = load_document(path)
chunks = chunk_records(records)
reset()
add_chunks(chunks, embed_passages([c["text"] for c in chunks]))
print(f"Indexed {len(chunks)} chunks\n")

# Answer (Phase 4)
result = answer_question(question, length=length)
print("=" * 64)
print(f"Q: {question}   (length={length})")
print("=" * 64)
print(result["answer"])
print("\n--- Sources ---")
if result["refused"]:
    print("(refused — answer not supported by the documents)")
else:
    for s in result["sources"]:
        print(f"[{s['n']}] {s['source']} p{s['page']}  (score {s['score']})")
