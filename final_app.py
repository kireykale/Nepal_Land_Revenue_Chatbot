import json
import hashlib
import streamlit as st # type: ignore
import ollama # type: ignore
import chromadb # type: ignore
from pathlib import Path


st.set_page_config(page_title="Nepal Land Revenue Chatbot")
st.title("Nepal Land Revenue Chatbot")


KB_PATH        = "qa_knowledge_base.json"
CHROMA_DIR     = "./chroma_db"
COLLECTION     = "nepal_land_revenue"
EMBED_MODEL    = "nomic-embed-text"   # run: ollama pull nomic-embed-text
CHAT_MODEL     = "llama3.2"
TOP_K          = 3                    # how many chunks to retrieve



# STEP 1 — LOAD JSON

def load_knowledge_base(path: str) -> list[dict]:
    kb_path = Path(path)
    if not kb_path.exists():
        st.error(f"Knowledge base file not found: '{path}'")
        st.stop()
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


# STEP 2 — CHUNK so that each Q&A pair becomes one chunk.

def build_chunks(kb: list[dict]) -> list[dict]:
    chunks = []
    for i, item in enumerate(kb):
        chunk_text = f"Question: {item['question']}\nAnswer: {item['answer']}"
        chunks.append({
            "id":       str(i),
            "text":     chunk_text,
            "question": item["question"],
            "answer":   item["answer"],
        })
    return chunks


# STEP 4 — EMBED + STORE IN CHROMADB
import hashlib

def file_hash(file_path):
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    current_hash = file_hash(KB_PATH)

    # Check if collection exists and is up to date
    existing = [c.name for c in client.list_collections()]
    if COLLECTION in existing:
        collection = client.get_collection(COLLECTION)
        stored_hash = collection.metadata.get("kb_hash", "")
        if stored_hash == current_hash:
            # KB unchanged — reuse existing vectors
            return collection
        else:
            # KB changed — delete and rebuild
            client.delete_collection(COLLECTION)

    # Build fresh collection
    kb     = load_knowledge_base(KB_PATH)
    chunks = build_chunks(kb)

    collection = client.create_collection(
        name=COLLECTION,
        metadata={"kb_hash": current_hash}
    )

    # Embed each chunk using ollama
    with st.spinner("Building vector index from knowledge base..."):
        for chunk in chunks:
            response  = ollama.embeddings(model=EMBED_MODEL, prompt=chunk["text"])
            embedding = response["embedding"]

            collection.add(
                ids        =[chunk["id"]],
                embeddings =[embedding],
                documents  =[chunk["text"]],
                metadatas  =[{"question": chunk["question"], "answer": chunk["answer"]}],
            )

    return collection


# STEP 5 — RETRIEVE

def retrieve(query: str, collection, top_k: int = TOP_K) -> list[dict]:
    response  = ollama.embeddings(model=EMBED_MODEL, prompt=query)
    embedding = response["embedding"]

    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
    )

    chunks = []
    for meta in results["metadatas"][0]:
        chunks.append({
            "question": meta["question"],
            "answer":   meta["answer"],
        })
    return chunks


# BUILD SYSTEM PROMPT

STATIC_SYSTEM_PROMPT = """
You are a professional customer support assistant for Nepal Land Revenue services.

Rules:
- Answer clearly and politely in the same language the user uses.
- Be short and helpful.
- Prioritize the KNOWLEDGE BASE answers below over your general knowledge.
- If the answer is not in the knowledge base and you are unsure, say the issue will be forwarded to customer service.
- Do not make up land laws, fees, or processes.
"""

def build_system_prompt(retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        return STATIC_SYSTEM_PROMPT

    kb_section = "\n\n## KNOWLEDGE BASE (use these answers if relevant):\n"
    for item in retrieved_chunks:
        kb_section += f"\nQ: {item['question']}\nA: {item['answer']}\n"

    return STATIC_SYSTEM_PROMPT + kb_section


# INIT — Load ChromaDB collection once
collection = get_chroma_collection()


# SESSION MEMORY
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# USER INPUT
if prompt := st.chat_input("Ask your question here..."):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        # RAG: retrieve relevant chunks, then build prompt
        retrieved      = retrieve(prompt, collection)
        system_prompt  = build_system_prompt(retrieved)

        MAX_HISTORY    = 4
        recent_messages = st.session_state.messages[-MAX_HISTORY:]

        stream = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                *recent_messages,
            ],
            stream=True,
            options={
                "num_predict": 250,
                "temperature": 0.2,
            }
        )

        for chunk in stream:
            token = chunk["message"]["content"]
            full_response += token
            message_placeholder.markdown(full_response + "▌")

    st.session_state.messages.append({"role": "assistant", "content": full_response})
