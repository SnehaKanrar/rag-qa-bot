"""
STEP 2: RETRIEVAL + GENERATION
--------------------------------
This module:
1. Loads the FAISS index built by ingest.py
2. Given a question, retrieves the most relevant chunks
3. Builds a prompt with those chunks as context
4. Sends it to an LLM (Groq, free tier) and returns the answer + sources

You need a free Groq API key: https://console.groq.com/keys
Set it as an environment variable: GROQ_API_KEY=your_key_here
"""

import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq

INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "index")
TOP_K = 3  # how many chunks to retrieve per question

_embed_model = None
_index = None
_chunks_data = None


def _load_resources():
    """Lazy-loads the embedding model, FAISS index, and chunk metadata (only once)."""
    global _embed_model, _index, _chunks_data
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    if _index is None:
        _index = faiss.read_index(os.path.join(INDEX_DIR, "faiss.index"))
    if _chunks_data is None:
        with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
            _chunks_data = pickle.load(f)
    return _embed_model, _index, _chunks_data


def retrieve(question, top_k=TOP_K):
    """Returns the top_k most relevant chunks for a given question, with their sources."""
    model, index, data = _load_resources()

    query_embedding = model.encode([question], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "text": data["chunks"][idx],
            "source": data["metadata"][idx]["source"],
            "chunk_id": data["metadata"][idx]["chunk_id"],
            "score": float(score),
        })
    return results


def build_prompt(question, retrieved_chunks):
    """Builds the augmented prompt: instructions + retrieved context + the question."""
    context = "\n\n".join(
        f"[Source: {c['source']}, chunk {c['chunk_id']}]\n{c['text']}"
        for c in retrieved_chunks
    )

    prompt = f"""You are a helpful assistant that answers questions using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information in the provided documents to answer that."
Do not make up information. Cite which source(s) you used.

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def generate_answer(question, groq_api_key=None):
    """Full RAG pipeline: retrieve chunks -> build prompt -> call LLM -> return answer + sources."""
    retrieved_chunks = retrieve(question)

    if not retrieved_chunks:
        return "No relevant information found in the documents.", []

    prompt = build_prompt(question, retrieved_chunks)

    client = Groq(api_key=groq_api_key or os.environ.get("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",  # fast + free-tier friendly on Groq
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    answer = response.choices[0].message.content
    sources = [f"{c['source']} (chunk {c['chunk_id']})" for c in retrieved_chunks]
    return answer, sources


if __name__ == "__main__":
    # Quick manual test from the command line
    q = input("Ask a question about your documents: ")
    answer, sources = generate_answer(q)
    print("\nANSWER:\n", answer)
    print("\nSOURCES:\n", sources)
