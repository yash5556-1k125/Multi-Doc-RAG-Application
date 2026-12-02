"""Multi-format high-speed file ingestion (PDF, DOCX, TXT) into per-chat ChromaDB."""

import os
import shutil
from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    PERSIST_DIR,
    get_chat_db_dir,
)


def load_single_file(file_path: Path) -> List[Document]:
    """Fast, resilient loader for PDF, DOCX, and TXT files."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()
    docs: List[Document] = []

    if ext == ".pdf":
        try:
            from langchain_community.document_loaders import PyPDFium2Loader
            docs = PyPDFium2Loader(str(file_path)).load()
        except Exception:
            from langchain_community.document_loaders import PyPDFLoader
            docs = PyPDFLoader(str(file_path)).load()

    elif ext == ".docx":
        try:
            import docx
            doc = docx.Document(str(file_path))
            full_text = []
            for para in doc.paragraphs:
                txt = para.text.strip()
                if txt:
                    full_text.append(txt)
            for table in doc.tables:
                for row in table.rows:
                    row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_txt:
                        full_text.append(row_txt)
            content = "\n\n".join(full_text)
            docs = [Document(page_content=content, metadata={"source": file_path.name, "page": 1})]
        except Exception as e:
            raise RuntimeError(f"Error reading Word document {file_path.name}: {e}")

    elif ext in (".txt", ".md", ".csv", ".json", ".py", ".log"):
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            docs = [Document(page_content=content, metadata={"source": file_path.name, "page": 1})]
        except Exception as e:
            raise RuntimeError(f"Error reading text file {file_path.name}: {e}")

    else:
        raise ValueError(f"Unsupported file format: {ext}. Supported formats: PDF, DOCX, TXT, MD, CSV, JSON.")

    for d in docs:
        if "source" not in d.metadata:
            d.metadata["source"] = file_path.name

    return docs


def ingest_files(file_paths: List[Path], persist_dir: Path, clear_existing: bool = False) -> int:
    """
    Ingest multiple files into the target persist_dir vector store.
    If clear_existing is True, the database is wiped before adding.
    Returns total chunk count added.
    """
    all_raw_docs: List[Document] = []
    for fp in file_paths:
        try:
            file_docs = load_single_file(fp)
            all_raw_docs.extend(file_docs)
        except Exception as exc:
            print(f"Warning: Failed to load {fp}: {exc}")

    if not all_raw_docs:
        raise ValueError("No valid document content could be extracted from uploaded files.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(all_raw_docs)
    for chunk in chunks:
        chunk.page_content = chunk.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

    if clear_existing and persist_dir.exists():
        try:
            shutil.rmtree(persist_dir)
        except Exception:
            pass

    persist_dir.mkdir(parents=True, exist_ok=True)

    from rag import get_cached_embeddings
    embeddings = get_cached_embeddings()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    return len(chunks)


def ingest_pdf(pdf_path: Path, persist_dir: Path = PERSIST_DIR) -> int:
    """Backward-compatible ingest for a single PDF."""
    return ingest_files([pdf_path], persist_dir=persist_dir, clear_existing=True)
