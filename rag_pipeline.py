import base64
import uuid
from typing import Any, Dict, List

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL, GOOGLE_API_KEY, LLM_MODEL

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a document assistant. Answer using ONLY the context below.\n"
     "If the context does not contain the answer, say that you cannot find it "
     "in the uploaded documents.\n"
     "Cite the sources you use, for example (Source 1).\n\n"
     "CONTEXT:\n{context}"),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the embedding model once and reuse it."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
                                 model_kwargs={"device": "cpu"})


def describe_image(data: bytes, mime_type: str) -> str:
    """Let Gemini read an image: its text plus a short description."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
    message = HumanMessage(content=[
        {"type": "text", "text": "Write out all text in this image, then describe "
                                 "what it shows, including any charts or tables."},
        {"type": "image_url", "image_url": url},
    ])
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=GOOGLE_API_KEY)
    return (llm | StrOutputParser()).invoke([message])


def create_vectorstore(chunks: List) -> Chroma:
    """Build a fresh in-memory index, so old uploads never mix with new ones."""
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=f"rag-{uuid.uuid4().hex}",
    )


def format_docs(docs: List) -> str:
    return "\n\n".join(
        f"Source {i} ({doc.metadata.get('source', 'unknown')}):\n{doc.page_content}"
        for i, doc in enumerate(docs, 1)
    )


def process_query(question: str, vectorstore: Chroma, top_k: int,
                  history: List) -> Dict[str, Any]:
    """Answer one question. Returns a stream of answer text and the chunks it is based on."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    docs = vectorstore.similarity_search(question, k=top_k)
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=GOOGLE_API_KEY)
    chain = PROMPT | llm | StrOutputParser()
    stream = chain.stream({
        "context": format_docs(docs),
        "history": history[-6:],  # last 3 questions and answers
        "question": question,
    })
    return {"stream": stream, "sources": docs}
