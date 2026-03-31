# ==============================
# RAG Resume Analyzer (Single File)
# ==============================

import streamlit as st
import PyPDF2
import faiss
import numpy as np
import requests
import os
from sentence_transformers import SentenceTransformer

# ==============================
# CONFIG
# ==============================
GROQ_API_KEY = "my_api_key"
# GROQ_API_KEY = os.getenv("my_api_key")  # set in environment
GROQ_MODEL = "llama-3.3-70b-versatile"

FAISS_INDEX = "faiss.index"
CHUNKS_FILE = "chunks.npy"

# ==============================
# LOAD EMBEDDING MODEL
# ==============================
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_model()

def get_embeddings(texts):
    return embedder.encode(texts, convert_to_numpy=True)

# ==============================
# GROQ API CALL
# ==============================
def groq_chat(messages):
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.2
    }

    response = requests.post(url, headers=headers, json=payload)
    
    try:
        return response.json()["choices"][0]["message"]["content"]
    except:
        return str(response.text)

# ==============================
# STREAMLIT UI
# ==============================
st.set_page_config(page_title="Resume RAG", layout="wide")
st.title("📄 Resume Analyzer (RAG + Groq)")

# ==============================
# SESSION STATE
# ==============================
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = None

# ==============================
# UPLOAD (ONLY ONCE)
# ==============================
st.sidebar.header("Upload Resume (PDF only)")

uploaded_file = st.sidebar.file_uploader(
    "Upload your resume",
    type=["pdf"],
    accept_multiple_files=False
)

# ==============================
# PROCESS RESUME
# ==============================
if uploaded_file and st.session_state.index is None:

    st.sidebar.info("Processing resume...")

    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    # Chunking
    chunks = [text[i:i+500] for i in range(0, len(text), 450)]

    # Embedding
    embeddings = get_embeddings(chunks)

    # FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))

    # Save in session
    st.session_state.index = index
    st.session_state.chunks = chunks

    st.sidebar.success("Resume processed successfully!")

elif uploaded_file and st.session_state.index is not None:
    st.sidebar.warning("Resume already uploaded!")

# ==============================
# MAIN UI
# ==============================
st.subheader("💬 Ask Questions About Your Resume")

query = st.text_input("Enter your question")

# ==============================
# QUERY PROCESSING (RAG)
# ==============================
if query:

    if st.session_state.index is None:
        st.warning("Upload resume first!")
    else:
        # Embed query
        q_emb = get_embeddings([query]).astype("float32")

        # Retrieve top chunks
        D, I = st.session_state.index.search(q_emb, k=5)
        retrieved_chunks = [st.session_state.chunks[i] for i in I[0]]

        # Show retrieved chunks (optional but good for evaluation)
        with st.expander("🔍 Retrieved Context"):
            for i, chunk in enumerate(retrieved_chunks):
                st.write(f"**Chunk {i+1}:** {chunk[:300]}...")

        # Build prompt
        context = "\n".join(retrieved_chunks)

        messages = [
            {
                "role": "system",
                "content": "You are a resume assistant. Be precise and structured. Answer only from the given resume. If not found, say 'Not mentioned in resume'."
            },
            {
                "role": "user",
                "content": f"""
                Resume Context:
                {context}

                Question:
                {query}
                """
            }
        ]

        # Generate answer
        answer = groq_chat(messages)

        st.write("### 🤖 Answer")
        st.success(answer)