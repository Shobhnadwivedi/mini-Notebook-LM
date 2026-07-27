"""test_phase2.py — quick manual check of the ingestion pipeline."""
import sys
from extract import load_document
from chunker import chunk_records

if len(sys.argv) < 2:
    print("Usage: python test_phase2.py <path-to-file>")
    sys.exit(1)

path = sys.argv[1]
records = load_document(path)
print(f"Extracted {len(records)} page-record(s) from {path}")
for r in records[:3]:
    print(f"  page {r['page']:>3} | {r['method']:>6} | {len(r['text'])} chars")

chunks = chunk_records(records)
print(f"\nProduced {len(chunks)} chunk(s)")
if chunks:
    c = chunks[0]
    print(f"\nFirst chunk id={c['id']}  (source={c['source']} p{c['page']}):")
    print("-" * 60)
    print(c["text"][:400])
