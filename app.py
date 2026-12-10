"""Streamlit chat app: answers questions from the documents in data/ using Gemini + Chroma."""

import os
from pathlib import Path

import chromadb
import streamlit as st
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter

# On Streamlit Community Cloud the key lives in the app secrets; locally it comes from .env / env vars.
if "GEMINI_API_KEY" not in os.environ:
    try:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

DATA_DIR = Path(__file__).parent / "data"
EMBED_MODEL = "gemini-embedding-2"
CHAT_MODEL = "gemini-3.5-flash-lite"
DIMENSIONS = 768
CHUNK_SIZE = 350
CHUNK_OVERLAP = 60
TOP_K = 3
MAX_DISTANCE = 0.6  # cosine distance; chunks further away than this are treated as irrelevant


@st.cache_resource
def get_client():
    return genai.Client()  # reads GEMINI_API_KEY


def embed_texts(texts, task_type):
    # One request per text: passing a list makes the model merge the texts into a single embedding.
    vectors = []
    for text in texts:
        result = get_client().models.embed_content(
            model=EMBED_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS, task_type=task_type),
        )
        vectors.append(result.embeddings[0].values)
    return vectors


@st.cache_resource(show_spinner="Indexing documents...")
def get_collection():
    collection = chromadb.Client().get_or_create_collection(
        "documents", configuration={"hnsw": {"space": "cosine"}}
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks, sources = [], []
    for path in sorted(DATA_DIR.glob("*.md")):
        for piece in splitter.split_text(path.read_text(encoding="utf-8")):
            chunks.append(piece)
            sources.append(path.name)
    if chunks:
        embeddings = embed_texts(chunks, "RETRIEVAL_DOCUMENT")
        collection.add(
            ids=[f"chunk-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": s} for s in sources],
        )
    return collection


def answer(question, history):
    collection = get_collection()
    query_vector = embed_texts([question], "RETRIEVAL_QUERY")[0]
    hits = collection.query(query_embeddings=[query_vector], n_results=TOP_K)
    context = [
        (doc, meta["source"])
        for doc, meta, dist in zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0])
        if dist <= MAX_DISTANCE
    ]
    if not context:
        return "I could not find this in the documents."

    context_text = "\n\n".join(f"[{src}]\n{doc}" for doc, src in context)
    conversation = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = f"""You answer questions using only the context below. If the answer is not in the context, say you do not know.
Answer in the same language as the question.

Context:
{context_text}

Conversation so far:
{conversation}

Question: {question}
"""
    response = get_client().models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text.strip()


st.set_page_config(page_title="Document Chatbot", page_icon="💬")
st.title("Document Chatbot")
st.caption("Ask questions about the company documents in this app.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Type your question"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = answer(question, st.session_state.messages[:-1])
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
