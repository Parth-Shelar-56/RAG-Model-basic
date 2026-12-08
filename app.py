"""Streamlit RAG chatbot powered by the Gemini API.  Run: streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from rag import GeminiRAG, VectorStore, build_chunks

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = 0.3

st.set_page_config(page_title="Gemini RAG Chatbot", page_icon="📚", layout="wide")

# ---- session state ---------------------------------------------------------
st.session_state.setdefault("store", VectorStore())
st.session_state.setdefault("messages", [])

# ---- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Retrieval settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 12, 5)
    chunk_size = st.slider("Chunk size (chars)", 300, 2000, 1000, step=100)
    overlap = st.slider("Chunk overlap (chars)", 0, 500, 200, step=50)

    st.divider()
    st.header("📄 Knowledge base")
    files = st.file_uploader(
        "Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    if st.button("Index documents", type="primary", disabled=not (files and API_KEY)):
        rag = GeminiRAG(API_KEY, MODEL)
        store: VectorStore = st.session_state.store
        with st.status("Indexing…", expanded=True) as status:
            for f in files:
                if f.name in store.sources:
                    st.write(f"↻ Re-indexing **{f.name}**")
                    store.remove_source(f.name)
                chunks = build_chunks(f.name, f.getvalue(), chunk_size, overlap)
                if not chunks:
                    st.write(f"⚠️ No text found in **{f.name}** (scanned PDF?)")
                    continue
                try:
                    store.add(chunks, rag.embed_documents(chunks))
                    st.write(f"✅ **{f.name}** → {len(chunks)} chunks")
                except Exception as e:
                    st.write(f"❌ **{f.name}** failed: {e}")
            status.update(label=f"Done — {len(store)} chunks indexed", state="complete")

    store = st.session_state.store
    if store.sources:
        st.caption(f"{len(store)} chunks from {len(store.sources)} file(s):")
        for s in store.sources:
            st.markdown(f"- {s}")
    if st.button("🗑️ Clear knowledge base & chat"):
        st.session_state.store = VectorStore()
        st.session_state.messages = []
        st.rerun()


# ---- main chat -------------------------------------------------------------
if not API_KEY:
    st.warning("`GEMINI_API_KEY` not found. Create a `.env` file (see `.env.example`) and restart.")

st.title("📚 Chat with your documents")
st.caption("Retrieval-Augmented Generation with Gemini + Streamlit")


def render_sources(hits):
    with st.expander(f"Sources ({len(hits)})"):
        for i, h in enumerate(hits, 1):
            page = f", p.{h['page']}" if h["page"] else ""
            st.markdown(f"**[{i}] {h['source']}{page}** — similarity `{h['score']:.3f}`")
            st.caption(h["text"][:500] + ("…" if len(h["text"]) > 500 else ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

if prompt := st.chat_input("Ask something about your documents…"):
    if not API_KEY:
        st.error("GEMINI_API_KEY is not set. Add it to your .env file and restart the app.")
        st.stop()

    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        rag = GeminiRAG(API_KEY, MODEL)
        store = st.session_state.store
        try:
            # include the previous user turn so follow-ups ("and what about X?") retrieve well
            prev = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
            hits = store.search(rag.embed_query(f"{prev}\n{prompt}".strip()), top_k)
            if not len(store):
                st.info("No documents indexed yet — answering without context.")
            answer = st.write_stream(rag.stream_answer(prompt, hits, history, TEMPERATURE))
            sources = [
                {"source": c.source, "page": c.page, "text": c.text, "score": s} for c, s in hits
            ]
            if sources:
                render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.session_state.messages.pop()   # drop the unanswered user turn
            st.error(f"Error: {e}")