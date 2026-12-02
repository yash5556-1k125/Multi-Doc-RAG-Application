# Multi-Doc RAG Application

An end-to-end Retrieval-Augmented Generation (RAG) web application that ingests multi-format documents (PDF, DOCX, TXT, MD, CSV, JSON, PY, LOG), generates local embeddings, stores vectors in isolated per-chat ChromaDB partitions, retrieves relevant chunks, and streams grounded answers via a multi-LLM fallback chain (Groq, Google Gemini, and Cohere).

## Architecture

1. **Multi-Format Loading** (`ingest.py`) — Uses `PyPDFium2Loader` (with `PyPDFLoader` fallback) for PDFs, `python-docx` for `.docx` Word documents (paragraphs and tables), and UTF-8 text reading for `.txt`, `.md`, `.csv`, `.json`, `.py`, and `.log`.
2. **Text Splitting** (`RecursiveCharacterTextSplitter`) — Splits documents into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`).
3. **Local Embeddings** (`HuggingFaceEmbeddings`) — Generates 384-dimensional embeddings locally using `sentence-transformers/all-MiniLM-L6-v2` cached in memory.
4. **Per-Chat Vector Store** (`Chroma`) — Persists vectors per conversation in `chroma_dbs/<conv_id>/` for isolated multi-document sessions.
5. **Retriever + Multi-LLM Fallback** (`rag.py`) — Fetches top-`k` (`TOP_K = 4`) chunks and routes prompts through `LLM_CHAIN` in `config.py` (`Groq` → `Gemini` → `Cohere`) with automatic retry/fallback.
6. **Web UI & SSE Pipeline** (`app.py`, `templates/index.html`) — Flask server with multi-file upload, session history (`history.json`), and real-time Server-Sent Events (`/ask`) visualizing each RAG stage.

## Project Structure

```text
Multi-Doc-RAG-Application/
├── app.py             # Flask web UI & SSE API server
├── templates/
│   └── index.html     # Web chat, upload tray, and live pipeline panel
├── config.py          # Paths, LLM fallback chain, and chunking settings
├── ingest.py          # Multi-format loading, chunking, and ChromaDB ingestion
├── rag.py             # Retriever, prompt synthesis, and multi-LLM fallback
├── data/              # Uploaded session files and sample PDFs
├── chroma_dbs/        # Per-conversation ChromaDB directories
├── run.bat            # Windows launcher
├── requirements.txt
├── .env.example
└── README.md
```

## Working

1. **Isolated Chat Session**
   - Each conversation is identified by a `conv_id` and gets its own upload directory (`data/<conv_id>/`) and vector database (`chroma_dbs/<conv_id>/`).
   - Conversation metadata, attached filenames, and chat messages are stored in `history.json`.

2. **Multi-File Upload & Ingestion (`POST /upload`)**
   - Users attach one or more files (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`, `.py`, `.log`) from the chat composer.
   - `ingest_files()` in `ingest.py` extracts text (`PyPDFium2Loader` with `PyPDFLoader` fallback for PDF, `python-docx` for DOCX, UTF-8 reader for text/code files), splits it into overlapping chunks (`CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 200`), generates 384-dimensional embeddings via the cached `sentence-transformers/all-MiniLM-L6-v2` model, and persists them into `chroma_dbs/<conv_id>/`.
   - Additional files uploaded to the same session are appended to the existing session vector store.

3. **Real-Time RAG Query Pipeline (`GET /ask` via SSE)**
   - **Step 1 — Vector DB Check:** Confirms `chroma_dbs/<conv_id>/chroma.sqlite3` exists and counts indexed chunks.
   - **Step 2 — Encoder & Retriever:** Binds the cached `all-MiniLM-L6-v2` embeddings and loads the Chroma retriever (`TOP_K = 4`).
   - **Step 3 — Similarity Search:** Retrieves the top 4 most relevant chunks and streams their source names, page numbers, and snippets to the UI's live pipeline panel.
   - **Step 4 — Prompt Synthesis:** Combines `SYSTEM_PROMPT`, the retrieved chunks, and the user's question into a grounded prompt.
   - **Step 5 — Multi-LLM Fallback:** `ask_llm_with_fallback()` tries each configured model in `LLM_CHAIN` (`Groq – GPT-OSS 120B` → `Gemini 2.5 Flash` → `Gemini 3.5 Flash Lite` → `Groq – Qwen 3.8 27B` → `Cohere – Command-R+`), retrying transient HTTP errors (`429`, `500`, `502`, `503`, `504`) before falling back to the next provider.
   - **Step 6 — Persistence & Output:** Saves the question, answer, model used, and cited chunks to `history.json` and streams the final `result` event to render Markdown and source citations in the UI.


