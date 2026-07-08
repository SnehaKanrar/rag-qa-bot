"""
STEP 1: INGESTION
------------------
This script does 3 things:
1. Loads all documents from the /data folder (.txt and .pdf supported)
2. Splits them into small overlapping chunks
3. Converts each chunk into an embedding vector and stores it in a FAISS index

Run this ONCE (or whenever you add new documents) before running the app.
Usage: python src/ingest.py
"""

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "index")
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 100   # overlap between chunks so context isn't cut off mid-idea


def load_documents():
    """Reads every .txt and .pdf file in /data and returns a list of (filename, text)."""
    documents = []
    for filename in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, filename)
        if filename.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                documents.append((filename, f.read()))
        elif filename.endswith(".pdf"):
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            documents.append((filename, text))
    return documents


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Splits text into overlapping chunks so we don't lose context at chunk boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def build_index():
    print("Loading documents from /data ...")
    documents = load_documents()
    if not documents:
        print("No documents found in /data. Add .txt or .pdf files and re-run.")
        return

    all_chunks = []       # the actual text of each chunk
    metadata = []          # which file + chunk number each chunk came from

    for filename, text in documents:
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            metadata.append({"source": filename, "chunk_id": i})

    print(f"Created {len(all_chunks)} chunks from {len(documents)} document(s).")

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")
    embeddings = model.encode(all_chunks, show_progress_bar=True, convert_to_numpy=True)

    # Normalize embeddings so we can use cosine similarity via inner product
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # IP = inner product (cosine sim after normalization)
    index.add(embeddings)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(INDEX_DIR, "faiss.index"))

    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadata": metadata}, f)

    print(f"Done. Index saved to {INDEX_DIR}/")


if __name__ == "__main__":
    build_index()
