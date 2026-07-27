# 📚 MiniLM Notebook — a local, grounded RAG assistant

A miniature, privacy-first alternative to NotebookLM. Upload PDFs (including
scanned ones), images, or text, and ask questions answered **strictly from your
sources** — with inline citations and honest refusals when the answer isn't there.

**Live demo:** <your-HF-Spaces-URL>

## Why it's different
- **Grounded, not guessing** — answers cite the exact source and page.
- **Refuses instead of hallucinating** — a two-layer relevance gate says
  "I couldn't find this in your sources" rather than inventing an answer.
- **Runs fully offline** — local embeddings, local vector store, local LLM
  (Ollama). No data leaves the machine in dev mode.

## Architecture

    upload → extract (+OCR for scans) → chunk → embed (bge-base)
      → vector search (ChromaDB, HNSW) → cross-encoder rerank
      → relevance gate → grounded generation → answer + citations

## Anti-hallucination design
1. Strict grounding prompt (answer only from retrieved context).
2. Temperature 0 (deterministic, faithful decoding).
3. Retrieval-score gate (refuse before generation on total misses).
4. Model-level refusal (refuse when related-but-insufficient context).
5. Inline citations (every claim traces to a source + page).

## Tech stack & why
| Layer | Choice | Why |
|------|--------|-----|
| UI | Streamlit | Fastest Python→web app; free hosting |
| Parsing | PyMuPDF | Native text **and** page rendering for OCR |
| OCR | Tesseract | Free, offline, one dependency |
| Embeddings | BAAI/bge-base-en-v1.5 | Strong retrieval; local & free |
| Vector DB | ChromaDB | Embedded, persistent, stores metadata for citations |
| Reranker | bge-reranker-base | Cross-encoder precision on the shortlist |
| LLM | Qwen2.5-7B (Ollama) / Gemini Flash | Local free dev / free hosted demo |

## Run locally
```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
brew install ollama tesseract && ollama pull qwen2.5:7b
streamlit run app.py
```

## Limitations & next steps
Retrieval is bounded by what's in the documents; OCR adds noise on poor scans;
the knowledge base is per-session (ephemeral). Next: hybrid search (BM25 + dense),
RAGAS evaluation, and persistent multi-user storage.
