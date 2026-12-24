import re
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import fitz
import streamlit as st

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDFs")


@st.cache_resource(show_spinner="Loading models (first run takes a minute)...")
def load():
    from src.generation import generator
    from src.retrieval import retriever
    from src.ingestion.embedder import index_pdf
    from src.config import RAW_DIR
    return generator, retriever, index_pdf, RAW_DIR


generator, retriever, index_pdf, RAW_DIR = load()


def render_page(source, page, snippet):
    """Render a PDF page as an image with the matching text highlighted."""
    doc = fitz.open(RAW_DIR / source)
    pg = doc[page - 1]
    words = re.sub(r"[*#|_`>\-]+", " ", snippet).split()
    for i in range(0, min(len(words), 160), 4):
        phrase = " ".join(words[i:i + 4])
        if len(phrase) > 8:
            for r in pg.search_for(phrase):
                pg.add_highlight_annot(r)
    return pg.get_pixmap(dpi=110).tobytes("png")


def show_sources(sources, key):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources):
            st.markdown(f"**{s['source']}**, p. {s['page']}")
            st.caption(s["text"][:300] + "...")
            if st.checkbox("Show page with highlight", key=f"{key}-{i}"):
                st.image(render_page(s["source"], s["page"], s["text"]))


def show_timings(t):
    if t:
        parts = " · ".join(f"{k} {v:.2f}s" for k, v in t.items())
        st.caption(f"⏱ {parts} · total {sum(t.values()):.2f}s")


# ---- Sidebar ----
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Retrieval mode", ["vector", "hybrid", "hybrid+rerank"], index=1)
    docs = ["All documents"] + retriever.list_sources()
    choice = st.selectbox("Search in", docs)
    source = None if choice == "All documents" else choice

    st.divider()
    st.subheader("Add a PDF")
    up = st.file_uploader("PDF file", type="pdf")
    if up and st.button("Index PDF"):
        path = RAW_DIR / up.name
        path.write_bytes(up.getbuffer())
        t0 = time.perf_counter()
        with st.spinner("Parsing and embedding..."):
            n = index_pdf(path, retriever.get_collection(), retriever.get_embedder())
            retriever.refresh_index()
        if n:
            st.success(f"Indexed {n} chunks in {time.perf_counter() - t0:.0f}s")
            st.rerun()
        else:
            st.info("Already indexed (same file hash) or no readable text.")

# ---- Chat ----
if "messages" not in st.session_state:
    st.session_state.messages = []

for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_timings(m.get("timings"))
            show_sources(m.get("sources"), f"hist{idx}")

if q := st.chat_input("Ask a question about your documents"):
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            r = generator.answer(q, mode=mode, source=source, history=history)
        st.markdown(r["answer"])
        show_timings(r["timings"])
        show_sources(r["sources"], f"new{len(st.session_state.messages)}")

    st.session_state.messages.append({
        "role": "assistant", "content": r["answer"],
        "sources": r["sources"], "timings": r["timings"]})