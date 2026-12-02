"""Shared configuration for the PDF RAG system."""

from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = BASE_DIR / "data" / "DL.pdf"
CHROMA_DATABASES_DIR = BASE_DIR / "chroma_dbs"
PERSIST_DIR = BASE_DIR / "chroma_db"
HISTORY_FILE = BASE_DIR / "history.json"
DATA_DIR = BASE_DIR / "data"

CHROMA_DATABASES_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_chat_db_dir(conv_id: str) -> Path:
    """Return the dedicated Chroma persist directory for a specific conversation ID."""
    p = CHROMA_DATABASES_DIR / conv_id
    p.mkdir(parents=True, exist_ok=True)
    return p

LLM_CHAIN = [
    {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "label": "Groq – GPT-OSS 120B (Ultra-Fast)",
        "env_key": "GROQ_API_KEY",
    },
    {
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "label": "Gemini 2.5 Flash",
        "env_key": "GOOGLE_API_KEY",
    },
    {
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash Lite",
        "env_key": "GOOGLE_API_KEY",
    },
    {
        "provider": "groq",
        "model": "qwen/qwen3.8-27b",
        "label": "Groq – Qwen 3.8 27B",
        "env_key": "GROQ_API_KEY",
    },
    {
        "provider": "cohere",
        "model": "command-r-plus-08-2024",
        "label": "Cohere – Command-R+",
        "env_key": "COHERE_API_KEY",
    },
]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4


def load_env() -> None:
    """Load environment variables from the project .env or parent .env."""
    local_env = BASE_DIR / ".env"
    parent_env = BASE_DIR.parent / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=True)
    elif parent_env.exists():
        load_dotenv(parent_env, override=True)
    else:
        load_dotenv(override=True)
