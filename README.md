# 📄 Document Q&A Bot (RAG)

A Retrieval-Augmented Generation (RAG) system that answers questions about your own documents — with sources cited — instead of relying on an LLM's general training knowledge.

## What this project does

1. Loads your documents (course notes, company docs, PDFs, etc.)
2. Splits them into chunks and converts each chunk into a vector embedding
3. Stores these vectors in a FAISS index
4. When you ask a question, it retrieves the most relevant chunks and feeds them to an LLM (Groq/Llama) to generate a grounded, cited answer

## Architecture

```
Your Documents (data/)
        │
        ▼
   [ingest.py]  ── chunks text, creates embeddings, builds FAISS index
        │
        ▼
   index/faiss.index + index/chunks.pkl
        │
        ▼
   [rag.py]  ── retrieves relevant chunks for a question, builds prompt, calls LLM
        │
        ▼
   [app.py]  ── Streamlit chat UI
```

## Tech stack

| Component        | Tool                              |
|-------------------|------------------------------------|
| Embeddings        | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store      | FAISS                             |
| LLM               | Groq API (Llama 3.1 8B, free tier) |
| UI                | Streamlit                         |

---

## Step-by-step: how to run this on your machine

### Step 1 — Get the code onto your computer
```bash
git clone <your-repo-url>
cd rag-qa-bot
```
(Or if you downloaded this as a folder, just open a terminal and `cd` into it.)

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Add your own documents
Replace or add files inside the `data/` folder. Supports `.txt` and `.pdf`.
```bash
# Example: copy your own files in
cp ~/Downloads/my_notes.pdf data/
```
A sample file (`sample_course_notes.txt`) is included so you can test the pipeline immediately without your own documents.

### Step 5 — Get a free Groq API key
1. Go to https://console.groq.com/keys
2. Sign up (free) and create an API key
3. Either:
   - Set it as an environment variable:
     ```bash
     export GROQ_API_KEY=your_key_here      # On Windows: set GROQ_API_KEY=your_key_here
     ```
   - Or just paste it into the sidebar when the Streamlit app opens (Step 7)

### Step 6 — Build the index (run this whenever you add/change documents)
```bash
python src/ingest.py
```
You should see output like:
```
Loading documents from /data ...
Created 7 chunks from 1 document(s).
Loading embedding model (all-MiniLM-L6-v2)...
Generating embeddings...
Done. Index saved to index/
```

### Step 7 — Launch the app
```bash
streamlit run app.py
```
This opens a browser tab (usually `http://localhost:8501`). Enter your Groq API key in the sidebar if you haven't set it as an environment variable, then start asking questions in the chat box.

### Step 8 (optional) — Test retrieval from the command line without the UI
```bash
python src/rag.py
```
This lets you type a question directly in the terminal and see the answer + sources.

---

## Deploying it live (so you have a demo link for LinkedIn/resume)

**Streamlit Community Cloud (free, easiest):**
1. Push this repo to GitHub
2. Go to https://share.streamlit.io, sign in with GitHub
3. Select your repo, set the main file to `app.py`
4. Add `GROQ_API_KEY` under "Secrets" in the app settings
5. Deploy — you'll get a public URL like `yourapp.streamlit.app`

---

## Project structure
```
rag-qa-bot/
├── data/                  # Your source documents (.txt, .pdf)
├── index/                 # Generated FAISS index + chunk metadata (created after running ingest.py)
├── src/
│   ├── ingest.py           # Loads, chunks, embeds documents into FAISS
│   └── rag.py               # Retrieval + prompt building + LLM call
├── app.py                 # Streamlit chat interface
├── requirements.txt
└── README.md
```

## Possible improvements (good talking points for interviews)

- Add a confidence threshold: if retrieval similarity scores are too low, explicitly say "not found in documents" instead of answering anyway
- Support more file types (`.docx`, `.md`, web pages)
- Add conversation memory so follow-up questions understand context
- Swap FAISS for a hosted vector DB (Pinecone/Weaviate) to show you understand production-scale considerations
- Add an evaluation script: a small set of Q&A pairs to measure retrieval accuracy

## License
MIT
