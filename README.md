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

