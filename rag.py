"""
Multi-LLM RAG engine with automatic fallback and per-chat vectorstore retrieval.
"""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    CHROMA_DATABASES_DIR,
    EMBEDDING_MODEL,
    LLM_CHAIN,
    PERSIST_DIR,
    TOP_K,
    get_chat_db_dir,
    load_env,
)

SYSTEM_PROMPT = (
    "You are a helpful AI assistant answering questions strictly from the provided "
    "document context. If the answer is not in the context, say so clearly. "
    "Cite source documents and page numbers when available. Keep answers clear, accurate, and well-structured."
)

_TRANSIENT_CODES = {429, 500, 502, 503, 504}
_embeddings_cache = None


def get_cached_embeddings():
    """Shared in-memory embedding model to prevent reloading weights on each query."""
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"batch_size": 64},
        )
    return _embeddings_cache


def _call_gemini(model: str, prompt: str, api_key: str) -> str:
    from google import genai
    client = genai.Client(api_key=api_key)
    chat = client.chats.create(
        model=model,
        config={"system_instruction": SYSTEM_PROMPT},
    )
    resp = chat.send_message(prompt)
    return resp.text or ""


def _call_groq(model: str, prompt: str, api_key: str) -> str:
    import httpx
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1024,
    }
    resp = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_cohere(model: str, prompt: str, api_key: str) -> str:
    payload = json.dumps({
        "model": model,
        "message": prompt,
        "preamble": SYSTEM_PROMPT,
        "max_tokens": 1024,
    }).encode()
    req = urllib.request.Request(
        "https://api.cohere.com/v1/chat",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return data["text"]


def _call_hf(model: str, prompt: str, api_key: str) -> str:
    import httpx
    url = f"https://router.huggingface.co/hf-inference/models/{model}"
    payload = {
        "inputs": f"[INST] {prompt} [/INST]",
        "parameters": {"max_new_tokens": 512, "return_full_text": False},
    }
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=45.0,
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list):
        return data[0].get("generated_text", "")
    return data.get("generated_text", "")


_PROVIDER_FUNCS = {
    "gemini": _call_gemini,
    "groq": _call_groq,
    "cohere": _call_cohere,
    "hf": _call_hf,
}


def ask_llm_with_fallback(
    prompt: str,
    max_retries: int = 2,
) -> Tuple[str, str]:
    """
    Try each LLM in LLM_CHAIN in order. Returns (answer, model_label_used).
    Raises RuntimeError if all providers fail.
    """
    load_env()
    errors = []
    for entry in LLM_CHAIN:
        api_key = os.getenv(entry["env_key"], "").strip()
        if not api_key:
            errors.append(f"{entry['label']}: env var {entry['env_key']} not set")
            continue

        fn = _PROVIDER_FUNCS.get(entry["provider"])
        if not fn:
            continue

        for attempt in range(max_retries):
            try:
                answer = fn(entry["model"], prompt, api_key)
                return answer, entry["label"]
            except Exception as exc:
                status_code = getattr(exc, "code", None)
                if status_code is None and hasattr(exc, "response"):
                    status_code = getattr(exc.response, "status_code", None)
                if status_code in _TRANSIENT_CODES and attempt < max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                detail = f"HTTP {status_code}" if status_code is not None else str(exc)
                errors.append(f"{entry['label']}: {detail}")
                break

    raise RuntimeError("All LLM providers failed:\n" + "\n".join(errors))


def resolve_db_dir(conv_id: str = None) -> Path:
    """Find the best vector database directory for this chat session."""
    if conv_id:
        return get_chat_db_dir(conv_id)
    if PERSIST_DIR.exists() and (PERSIST_DIR / "chroma.sqlite3").exists():
        return PERSIST_DIR
    return PERSIST_DIR


def load_retriever(persist_dir: Path = None, conv_id: str = None, k: int = TOP_K):
    """Load persisted Chroma vector store and return a LangChain retriever."""
    target_dir = persist_dir or resolve_db_dir(conv_id)
    if not (target_dir / "chroma.sqlite3").exists():
        raise FileNotFoundError(
            f"No vector database found for this chat. Please upload files (PDF, DOCX, TXT) first."
        )

    embeddings = get_cached_embeddings()
    vectorstore = Chroma(
        persist_directory=str(target_dir),
        embedding_function=embeddings,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def format_context(docs: List[Document]) -> str:
    sections = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Document")
        page = doc.metadata.get("page", 1)
        label = page if isinstance(page, (int, str)) else 1
        sections.append(f"[{source} | Chunk {i} | Page {label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def answer_question(
    retriever, question: str
) -> Tuple[str, List[Document], str]:
    """
    Retrieve relevant chunks, build grounded prompt, call LLM with fallback.
    Returns (answer, source_docs, model_label_used).
    """
    docs = retriever.invoke(question)
    context = format_context(docs)
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    answer, label = ask_llm_with_fallback(prompt)
    return answer, docs, label
