"""Vercel entry point (WSGI, standard library only). See docs/deploy.md.

Vercel's disk is ephemeral, so the index is rebuilt from knowledge_docs/ on cold start
(the embedded one only when hybrid search is first used) and documents are changed by committing and redeploying, not over HTTP.
"""
import hmac
import json
import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge_base import KnowledgeBase  # noqa: E402
from knowledge_provider import OpenAIKnowledgeProvider  # noqa: E402

MAX_BODY = 64 * 1024
_STATUS = {200: "200 OK", 400: "400 Bad Request", 401: "401 Unauthorized", 404: "404 Not Found",
           405: "405 Method Not Allowed", 413: "413 Content Too Large", 500: "500 Internal Server Error",
           502: "502 Bad Gateway", 503: "503 Service Unavailable"}
_lock = threading.Lock()
_databases = {}


class HTTPError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _provider():
    return OpenAIKnowledgeProvider(api_base=os.environ.get("KNOWLEDGE_API_BASE") or "https://api.openai.com/v1",
                                   api_key=os.environ.get("KNOWLEDGE_API_KEY"),
                                   chat_model=os.environ.get("KNOWLEDGE_CHAT_MODEL"),
                                   embedding_model=os.environ.get("KNOWLEDGE_EMBED_MODEL"))


def _open(mode):
    options = {}
    if mode == "hybrid":
        options = {"embed": _provider().embed, "embedding_id": os.environ["KNOWLEDGE_EMBED_MODEL"]}
    with _lock:
        if mode not in _databases:
            path = str(Path(tempfile.mkdtemp(prefix="knowledge-")) / "index.sqlite3")
            with KnowledgeBase(path, **options) as kb:
                kb.index_files(os.environ.get("KNOWLEDGE_DOCS_DIR") or ROOT / "knowledge_docs")
            _databases[mode] = path
    return KnowledgeBase(_databases[mode], **options)


def _authorize(environ):
    secret = os.environ.get("API_SECRET")
    if not secret:
        raise HTTPError(503, "API_SECRET is not configured")
    given = environ.get("HTTP_AUTHORIZATION", "")
    if not hmac.compare_digest(given.encode("latin-1", "replace"), b"Bearer " + secret.encode()):
        raise HTTPError(401, "invalid or missing bearer token")


def _body(environ):
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        raise HTTPError(400, "invalid Content-Length") from None
    if length > MAX_BODY:
        raise HTTPError(413, "request body too large")
    try:
        body = json.loads(environ["wsgi.input"].read(length) if length > 0 else b"")
    except ValueError:
        raise HTTPError(400, "body must be JSON") from None
    if not isinstance(body, dict):
        raise HTTPError(400, "body must be a JSON object")
    question, limit = body.get("question"), body.get("limit", 4)
    if not isinstance(question, str) or not question.strip() or len(question) > 8000:
        raise HTTPError(400, "question must be 1..8000 characters")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise HTTPError(400, "limit must be an integer from 1 to 20")
    if not isinstance(body.get("stream", False), bool):
        raise HTTPError(400, "stream must be a boolean")
    embeddings = bool(os.environ.get("KNOWLEDGE_EMBED_MODEL"))
    mode = body.get("mode", "hybrid" if embeddings else "fast")
    if mode not in ("fast", "hybrid"):
        raise HTTPError(400, "mode must be fast or hybrid")
    if mode == "hybrid" and not embeddings:
        raise HTTPError(400, "hybrid search requires KNOWLEDGE_EMBED_MODEL")
    return question, limit, mode, body.get("stream", False)


def _hits(hits):
    return [{"source": h.source, "start": h.start, "end": h.end, "text": h.text} for h in hits]


def _events(question, limit, mode):
    def event(name, data):
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()

    try:
        with _open(mode) as kb:
            generate = _provider().stream if os.environ.get("KNOWLEDGE_CHAT_MODEL") else lambda _, evidence: [evidence]
            for kind, value in kb.stream(question, generate, limit=limit):
                yield event(kind, _hits(value) if kind == "sources" else value)
        yield event("done", {})
    except Exception:
        traceback.print_exc()
        yield event("error", "model request failed")


def _route(environ):
    path = environ.get("PATH_INFO", "/").rstrip("/") or "/"
    method = environ["REQUEST_METHOD"]
    if path in ("/", "/health"):
        if method != "GET":
            raise HTTPError(405, "use GET")
        return {"ok": True, "hybrid": bool(os.environ.get("KNOWLEDGE_EMBED_MODEL")),
                "model": bool(os.environ.get("KNOWLEDGE_CHAT_MODEL")), "writable": False}
    if path not in ("/search", "/ask", "/documents"):
        raise HTTPError(404, "not found")
    _authorize(environ)
    if path == "/documents":
        raise HTTPError(405, "documents are read-only on Vercel; edit knowledge_docs/ and redeploy")
    if method != "POST":
        raise HTTPError(405, "use POST")
    question, limit, mode, stream = _body(environ)
    if path == "/ask" and stream:
        return _events(question, limit, mode)
    try:
        with _open(mode) as kb:
            if path == "/search":
                return {"hits": _hits(kb.search(question, limit=limit))}
            generate = _provider().complete if os.environ.get("KNOWLEDGE_CHAT_MODEL") else None
            answer = kb.ask(question, generate=generate, limit=limit)
    except Exception:
        if mode == "fast" and path == "/search":
            raise  # no model involved: a genuine server error
        traceback.print_exc()
        raise HTTPError(502, "model request failed") from None
    return {"answer": answer.text, "sources": _hits(answer.sources)}


def application(environ, start_response):
    status = 200
    try:
        result = _route(environ)
    except HTTPError as error:
        status, result = error.status, {"error": str(error)}
    except Exception:
        traceback.print_exc()
        status, result = 500, {"error": "internal error"}
    if isinstance(result, dict):
        payload = json.dumps(result, ensure_ascii=False).encode()
        start_response(_STATUS[status], [("Content-Type", "application/json; charset=utf-8"),
                                         ("Content-Length", str(len(payload)))])
        return [payload]
    start_response(_STATUS[200], [("Content-Type", "text/event-stream; charset=utf-8"),
                                  ("Cache-Control", "no-cache")])
    return result


app = application
