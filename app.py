"""Flask web UI — advanced multi-file RAG with per-chat vector databases."""

import gc
import json
import os
import shutil
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from werkzeug.utils import secure_filename

from config import (
    BASE_DIR,
    CHROMA_DATABASES_DIR,
    DATA_DIR,
    HISTORY_FILE,
    LLM_CHAIN,
    PERSIST_DIR,
    get_chat_db_dir,
    load_env,
)

load_env()

app = Flask(__name__)
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".json", ".py", ".log"}


def _load_history() -> dict:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"conversations": {}, "order": []}


def _save_history(data: dict) -> None:
    HISTORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_or_create_conv(conv_id: str | None) -> tuple[str, dict]:
    data = _load_history()
    if conv_id and conv_id in data["conversations"]:
        return conv_id, data
    cid = str(uuid.uuid4())
    data["conversations"][cid] = {
        "id": cid,
        "title": "New conversation",
        "created_at": datetime.utcnow().isoformat(),
        "messages": [],
        "files": [],
        "chunk_count": 0,
    }
    data["order"].insert(0, cid)
    _save_history(data)
    return cid, data


def _get_chat_stats(conv_id: str) -> tuple[bool, int]:
    """Check if chat has its own vector store and count chunks."""
    sqlite_f = CHROMA_DATABASES_DIR / conv_id / "chroma.sqlite3"
    if sqlite_f.exists():
        try:
            conn = sqlite3.connect(str(sqlite_f))
            c = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            conn.close()
            return True, c
        except Exception:
            return True, 0
    return False, 0


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.route("/")
def index():
    llm_status = []
    for entry in LLM_CHAIN:
        has_key = bool(os.getenv(entry["env_key"], "").strip())
        llm_status.append({"label": entry["label"], "available": has_key})
    return render_template("index.html", llm_status=llm_status)


@app.route("/api/stats")
def api_stats():
    """Return dashboard statistics."""
    conv_id = request.args.get("conv_id", "").strip() or None
    data = _load_history()
    total_convs = len(data["conversations"])
    total_msgs = sum(len(c.get("messages", [])) for c in data["conversations"].values())

    active_files = []
    if conv_id and conv_id in data["conversations"]:
        has_db, chunk_count = _get_chat_stats(conv_id)
        active_files = data["conversations"][conv_id].get("files", [])
    else:
        has_db = False
        chunk_count = 0
        for cid in data["conversations"]:
            h, c = _get_chat_stats(cid)
            if h:
                has_db = True
                chunk_count += c

    llm_status = []
    for entry in LLM_CHAIN:
        has_key = bool(os.getenv(entry["env_key"], "").strip())
        llm_status.append({"label": entry["label"], "provider": entry["provider"], "available": has_key})

    return jsonify({
        "conversations": total_convs,
        "messages": total_msgs,
        "chunks": chunk_count,
        "db_ready": has_db,
        "files": active_files,
        "llm_status": llm_status,
    })


@app.route("/api/history")
def api_history():
    data = _load_history()
    summaries = []
    for cid in data["order"]:
        conv = data["conversations"].get(cid)
        if conv:
            has_db, chunks = _get_chat_stats(cid)
            summaries.append({
                "id": conv["id"],
                "title": conv["title"],
                "created_at": conv["created_at"],
                "message_count": len(conv.get("messages", [])),
                "files": conv.get("files", []),
                "chunks": chunks,
            })
    return jsonify(summaries)


@app.route("/api/history/<conv_id>")
def api_history_conv(conv_id: str):
    data = _load_history()
    conv = data["conversations"].get(conv_id)
    if not conv:
        return jsonify({"error": "Conversation not found."}), 404
    has_db, chunks = _get_chat_stats(conv_id)
    conv_data = dict(conv)
    conv_data["chunks"] = chunks
    conv_data["db_ready"] = has_db
    return jsonify(conv_data)


@app.route("/api/history/new", methods=["POST"])
def api_history_new():
    cid, _ = _get_or_create_conv(None)
    return jsonify({"id": cid})


@app.route("/api/history/<conv_id>", methods=["DELETE"])
def api_history_delete(conv_id: str):
    data = _load_history()
    data["conversations"].pop(conv_id, None)
    if conv_id in data["order"]:
        data["order"].remove(conv_id)
    _save_history(data)

    chat_db_dir = get_chat_db_dir(conv_id)
    if chat_db_dir.exists():
        try:
            shutil.rmtree(chat_db_dir)
        except Exception:
            pass

    chat_upload_dir = DATA_DIR / conv_id
    if chat_upload_dir.exists():
        try:
            shutil.rmtree(chat_upload_dir)
        except Exception:
            pass

    return jsonify({"ok": True})


@app.route("/upload", methods=["POST"])
def upload_files():
    """Simultaneous multi-file upload (PDF, DOCX, TXT) into per-chat vector database."""
    conv_id = request.form.get("conv_id", "").strip() or None
    files = request.files.getlist("files") or request.files.getlist("pdf")
    if not files or all(not f.filename for f in files):
        return jsonify({"error": "No files selected."}), 400

    valid_files = []
    for file in files:
        if not file or not file.filename:
            continue
        fname = secure_filename(file.filename)
        if not fname:
            continue
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({"error": f"Unsupported format '{ext}'. Allowed: PDF, Word (.docx), Text (.txt, .md, .csv, .json, .py, .log)."}), 400
        valid_files.append((file, fname))

    if not valid_files:
        return jsonify({"error": "No valid files received."}), 400

    hist_before = _load_history()
    is_new_conv = not (conv_id and conv_id in hist_before["conversations"])
    cid, hist = _get_or_create_conv(conv_id)

    chat_upload_dir = DATA_DIR / cid
    chat_upload_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    saved_names = []
    for file, fname in valid_files:
        save_path = chat_upload_dir / fname
        file.save(save_path)
        saved_paths.append(save_path)
        saved_names.append(fname)

    try:
        from ingest import ingest_files
        chat_db = get_chat_db_dir(cid)
        chunk_count = ingest_files(saved_paths, persist_dir=chat_db, clear_existing=False)

        conv = hist["conversations"][cid]
        existing_files = set(conv.get("files", []))
        existing_files.update(saved_names)
        conv["files"] = list(existing_files)
        conv["chunk_count"] = conv.get("chunk_count", 0) + chunk_count
        _save_history(hist)

    except Exception as exc:
        if is_new_conv:
            hist["conversations"].pop(cid, None)
            if cid in hist["order"]:
                hist["order"].remove(cid)
            _save_history(hist)
            shutil.rmtree(chat_upload_dir, ignore_errors=True)
            shutil.rmtree(CHROMA_DATABASES_DIR / cid, ignore_errors=True)
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "message": f"Successfully indexed {len(saved_names)} file(s) ({chunk_count} chunks created).",
        "files": list(existing_files),
        "chunks": chunk_count,
        "conv_id": cid,
    })


@app.route("/ask")
def ask():
    """SSE endpoint — streams pipeline steps then the final answer, scoped to conv_id."""
    question = request.args.get("question", "").strip()
    conv_id = request.args.get("conv_id", "").strip() or None

    if not question:
        return jsonify({"error": "No question provided."}), 400

    hist_before = _load_history()
    if not (conv_id and conv_id in hist_before["conversations"]):
        @stream_with_context
        def no_db_stream():
            yield _sse("step", {"step": 1, "label": "Checking session vector store", "status": "running"})
            yield _sse("error", {"message": "No documents indexed for this chat session yet. Please attach files (PDF, DOCX, TXT) first."})
        return Response(no_db_stream(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    cid, hist = _get_or_create_conv(conv_id)

    @stream_with_context
    def generate():
        yield _sse("step", {"step": 1, "label": "Checking session vector store", "status": "running"})
        time.sleep(0.05)

        has_db, total_chunks = _get_chat_stats(cid)
        if not has_db:
            yield _sse("error", {"message": "No documents indexed for this chat session yet. Please attach files (PDF, DOCX, TXT) first."})
            return
        yield _sse("step", {"step": 1, "label": f"Vector DB active ({total_chunks} chunks indexed)", "status": "done"})

        yield _sse("step", {"step": 2, "label": "Binding in-memory embedding encoder", "status": "running"})
        try:
            from rag import load_retriever
            retriever = load_retriever(conv_id=cid)
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})
            return
        yield _sse("step", {"step": 2, "label": "Embedding encoder ready", "status": "done"})

        yield _sse("step", {"step": 3, "label": "Executing vector cosine similarity search", "status": "running"})
        try:
            docs = retriever.invoke(question)
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})
            return

        pages = sorted({
            doc.metadata["page"]
            for doc in docs
            if "page" in doc.metadata and isinstance(doc.metadata["page"], int)
        })
        chunks_preview = [
            {
                "source": doc.metadata.get("source", "Doc"),
                "page": doc.metadata.get("page", 1),
                "snippet": doc.page_content[:240].strip(),
            }
            for doc in docs
        ]
        yield _sse("step", {
            "step": 3,
            "label": f"Retrieved {len(docs)} high-relevance chunks",
            "status": "done",
            "chunks": chunks_preview,
        })

        yield _sse("step", {"step": 4, "label": "Synthesizing contextual grounded prompt", "status": "running"})
        from rag import SYSTEM_PROMPT, ask_llm_with_fallback, format_context
        context = format_context(docs)
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )
        yield _sse("step", {"step": 4, "label": "Prompt synthesis complete", "status": "done"})

        yield _sse("step", {"step": 5, "label": "Orchestrating LLM inference with fallback", "status": "running"})
        try:
            answer, model_used = ask_llm_with_fallback(prompt)
        except RuntimeError as exc:
            yield _sse("error", {"message": str(exc)})
            return
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})
            return
        yield _sse("step", {"step": 5, "label": f"Completed via {model_used}", "status": "done"})

        yield _sse("step", {"step": 6, "label": "Writing session history & caching context", "status": "running"})
        data = _load_history()
        conv = data["conversations"].get(cid)
        if conv:
            if len(conv.get("messages", [])) == 0:
                conv["title"] = question[:60] + ("…" if len(question) > 60 else "")

            conv["messages"].append({
                "role": "user",
                "content": question,
                "ts": datetime.utcnow().isoformat(),
            })
            conv["messages"].append({
                "role": "assistant",
                "content": answer,
                "model": model_used,
                "pages": pages,
                "chunks": chunks_preview,
                "ts": datetime.utcnow().isoformat(),
            })
            _save_history(data)

        yield _sse("step", {"step": 6, "label": "Session history committed", "status": "done"})

        yield _sse("result", {
            "answer": answer,
            "pages": pages,
            "chunks": chunks_preview,
            "model": model_used,
            "conv_id": cid,
        })

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, host="127.0.0.1", port=5000)
