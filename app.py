from pathlib import Path

import streamlit as st

from config import (BASE_DIR, CHUNK_OVERLAP, CHUNK_SIZE, LAYOUT, PAGE_ICON, PAGE_TITLE,
                    TOP_K_RETRIEVAL)
from rag_pipeline import create_vectorstore, describe_image, process_query
from utils.helpers import chunk_documents, load_document
from utils.logger import logger

AVATARS = {"user": "🧑‍🎓", "assistant": "🤖"}
QUICK_QUESTIONS = {
    "📝 Summarize": "Summarize the main points of the documents.",
    "🔑 Key terms": "List and explain the key terms in the documents.",
    "❓ Quiz me": "Create 5 quiz questions with answers from the documents.",
}
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout=LAYOUT)


def read_file(path: str) -> str:
    return Path(BASE_DIR, path).read_text(encoding="utf-8")


st.html(f"<style>{read_file('assets/style.css')}</style>")

st.session_state.setdefault("vectorstore", None)
st.session_state.setdefault("document_names", [])
st.session_state.setdefault("chunk_count", 0)
st.session_state.setdefault("messages", [])  
st.session_state.setdefault("sources", {})   
st.session_state.setdefault("uploader_key", 0)


def show_sources(docs):
    with st.expander(f"📚 Sources ({len(docs)})"):
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            where = meta.get("source", "unknown")
            if "page" in meta:
                where += f", page {meta['page']}"
            if "slide" in meta:
                where += f", slide {meta['slide']}"
            if "sheet" in meta:
                where += f", sheet {meta['sheet']}"
            if "row" in meta:
                where += f", row {meta['row']}"
            st.markdown(f"**Source {i}:** {where}")
            st.caption(doc.page_content[:200])


def reset_chat():
    st.session_state.messages = []
    st.session_state.sources = {}


# ---------- Header ----------
st.html(read_file("templates/header.html"))

# ---------- Sidebar: upload and settings ----------
with st.sidebar:
    st.header("📤 Your documents")
    files = st.file_uploader(
        "Choose one or more files",
        accept_multiple_files=True,
        key=f"uploader-{st.session_state.uploader_key}",
    )
    process_clicked = st.button("🚀 Process Documents", type="primary",
                                disabled=not files)

    with st.expander("⚙️ Advanced settings"):
        chunk_size = st.slider("Chunk Size", 500, 2000, CHUNK_SIZE, 100)
        chunk_overlap = st.slider("Chunk Overlap", 0, 400, CHUNK_OVERLAP, 50)
        top_k = st.slider("Retrieval Top-K", 1, 10, TOP_K_RETRIEVAL)

    st.divider()
    if st.button("🧹 Clear chat"):
        reset_chat()
        st.rerun()
    if st.button("🔄 Start over"):
        reset_chat()
        st.session_state.vectorstore = None
        st.session_state.document_names = []
        st.session_state.uploader_key += 1  
        st.rerun()

if process_clicked:
    with st.status("Processing your documents...") as status:
        try:
            st.write("📖 Reading files")
            docs, loaded, skipped = [], [], []
            for file in files:
                try:
                    docs += load_document(file.name, file.getvalue(),
                                          describe_image, skipped)
                    loaded.append(file.name)
                except Exception as e:
                    skipped.append(f"{file.name}: {e}")
            for note in skipped:
                st.warning(f"Skipped {note}")
            if not docs:
                raise ValueError("None of the files could be read.")
            st.write("✂️ Splitting into chunks")
            chunks = chunk_documents(docs, chunk_size, chunk_overlap)
            st.write("🧠 Creating embeddings")
            st.session_state.vectorstore = create_vectorstore(chunks)
            st.session_state.document_names = loaded
            st.session_state.chunk_count = len(chunks)
            reset_chat()
            status.update(label="Ready!", state="complete")
            st.toast("Documents are ready. Ask away!", icon="🎉")
            logger.info("Processed %d files into %d chunks", len(files), len(chunks))
        except Exception as e:
            logger.exception("Document processing failed")
            status.update(label="Processing failed", state="error")
            st.error(f"Error processing documents: {e}")

# ---------- Welcome screen ----------
if not st.session_state.vectorstore:
    st.html(read_file("templates/welcome.html"))
    st.html(read_file("templates/footer.html"))
    st.chat_input("Process a document to start chatting", disabled=True)
    st.stop()

# ---------- Dashboard and quick actions ----------
col1, col2, col3 = st.columns(3)
col1.metric("📄 Documents", len(st.session_state.document_names))
col2.metric("🧩 Chunks", st.session_state.chunk_count)
col3.metric("💬 Questions", len(st.session_state.messages) // 2)
st.caption("Loaded: " + ", ".join(st.session_state.document_names))

clicked = None
for column, (label, prompt) in zip(st.columns(3), QUICK_QUESTIONS.items()):
    if column.button(label):
        clicked = prompt

# ---------- Chat ----------
for number, (role, text) in enumerate(st.session_state.messages):
    with st.chat_message(role, avatar=AVATARS[role]):
        st.write(text)
        if number in st.session_state.sources:
            show_sources(st.session_state.sources[number])

typed = st.chat_input("Ask a question about your documents...")
question = typed or clicked

if question:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.write(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Searching your documents..."):
                result = process_query(question, st.session_state.vectorstore,
                                       top_k, st.session_state.messages)
            answer = st.write_stream(result["stream"])  # show words as they arrive
            st.session_state.messages += [("user", question), ("assistant", answer)]
            number = len(st.session_state.messages) - 1
            st.session_state.sources[number] = result["sources"]
            st.rerun() 
        except Exception as e:
            
            logger.exception("Query failed")
            st.error(f"Error: {e}")

if st.session_state.messages:
    chat = "\n\n".join(f"{role.upper()}: {text}"
                       for role, text in st.session_state.messages)
    st.download_button("⬇️ Download chat", chat, "chat.txt")

st.html(read_file("templates/footer.html"))
