# Multi-Doc RAG Assistant (Gemini)

A web app that answers questions about your own documents (PDF, Word, Excel, PowerPoint, CSV, JSON, HTML,
images, ZIP and plain-text or code files)
using Retrieval-Augmented Generation (RAG), and shows which passages it used.

## How it works

1. **Load**: text is extracted from each uploaded file.
2. **Chunk**: the text is split into overlapping pieces.
3. **Embed**: each chunk is turned into a vector with `all-MiniLM-L6-v2` (runs locally).
4. **Store**: vectors go into an in-memory Chroma database.
5. **Retrieve**: the chunks closest in meaning to the question are selected.
6. **Generate**: Google Gemini answers using only those chunks, with citations.

## Tech stack

Python, Streamlit, LangChain, ChromaDB, Sentence Transformers, Google Gemini API

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # macOS/Linux: cp .env.example .env
```

Put your API key from [Google AI Studio](https://aistudio.google.com/apikey) in `.env`, then run:

```bash
streamlit run app.py
```

The first run downloads the embedding model, so it takes longer.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | User interface |
| `templates/` | HTML for header, welcome cards and footer |
| `assets/style.css` | Page styling |
| `rag_pipeline.py` | Embeddings, vector store, retrieval, Gemini call |
| `utils/helpers.py` | File reading and chunking |
| `utils/logger.py` | Logging |
| `config.py` | Settings |

## Limitations

- Scanned PDFs, audio, video and old `.doc`, `.xls`, `.ppt` files are not supported.
- Images are sent to Google Gemini to be read.
- Documents and chat history are lost when the page is refreshed.
- Search uses only the latest question, so vague follow-ups may retrieve the wrong passages.
- Summaries of long documents are partial, because only the Top-K chunks are read.
- Retrieved text is sent to Google's API, so avoid confidential files.
