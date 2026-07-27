"""
app.py — NotebookLM-style RAG chatbot UI (Streamlit).

The UI is a THIN layer over the engine:
  - upload many files  -> build_index()  (Phases 2–3)
  - ask a question     -> answer_question()  (Phase 4)
Streamlit reruns this whole script top-to-bottom on every interaction,
so anything that must survive a rerun lives in st.session_state, and the
heavy models are loaded once as module singletons (embedder/reranker).
"""

import os
import streamlit as st

from extract import load_document
from chunker import chunk_records
from embedder import embed_passages
from vectorstore import add_chunks, reset
from rag import answer_question


# Bridge platform secrets -> environment variables for the engine.
try:
    for _k in ("LLM_PROVIDER", "GEMINI_API_KEY"):
        if _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass



UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="MiniLM Notebook", page_icon="📚", layout="wide")

# --- Persistent state (survives Streamlit's per-interaction reruns) ---
if "messages" not in st.session_state:
    st.session_state.messages = []          # chat history
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []     # names of sources in the KB


def build_index(files) -> int:
    """Save uploaded files, extract -> chunk -> embed -> store. Returns #chunks."""
    reset()                                  # rebuild the KB from scratch
    all_chunks = []
    for f in files:
        path = os.path.join(UPLOAD_DIR, f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())         # UploadedFile -> disk (load_document needs a path)
        all_chunks.extend(chunk_records(load_document(path)))
    if all_chunks:
        add_chunks(all_chunks, embed_passages([c["text"] for c in all_chunks]))
    return len(all_chunks)


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"**[{s['n']}]** `{s['source']}` — page {s['page']}  "
                f"·  relevance {s['score']}"
            )


# ---------------- Sidebar: sources + controls ----------------
with st.sidebar:
    st.header("📚 Your Sources")
    uploaded = st.file_uploader(
        "Upload PDFs, images, or text",
        type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("🔨 Build knowledge base", type="primary", use_container_width=True):
        if uploaded:
            with st.spinner("Reading, chunking, embedding your sources…"):
                n = build_index(uploaded)
            st.session_state.indexed_files = [f.name for f in uploaded]
            st.session_state.messages = []
            st.success(f"Indexed {n} chunks from {len(uploaded)} file(s).")
        else:
            st.warning("Upload at least one file first.")

    st.divider()
    length = st.radio(
        "Response length",
        ["concise", "standard", "detailed"],
        index=1,
        help="Controls both the model instruction and the max-token cap.",
    )

    if st.session_state.indexed_files:
        st.divider()
        st.caption("In your knowledge base:")
        for name in st.session_state.indexed_files:
            st.write("•", name)
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ---------------- Main: chat ----------------
st.title("📚 MiniLM Notebook")
st.caption("Ask questions grounded strictly in your uploaded sources — with citations, and honest refusals.")

if not st.session_state.indexed_files:
    st.info("👈 Upload one or more sources and click **Build knowledge base** to begin.")
else:
    # Replay history (Streamlit re-runs the script each interaction)
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_sources(msg.get("sources"))

    # New question
    if prompt := st.chat_input("Ask about your documents…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching your sources and composing a grounded answer…"):
                result = answer_question(prompt, length=length)
            st.markdown(result["answer"])
            render_sources(result["sources"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })
