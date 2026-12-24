"""WSGI application: routing, authentication and responses."""
import json
import os
import re
import traceback
from http.cookies import CookieError, SimpleCookie
from urllib.parse import parse_qsl, quote

import psycopg
from psycopg.types.json import Jsonb

from saas import auth, billing, plans, store
from saas.db import connect, limit
from saas.errors import HTTPError
from saas.http import UpstreamError

MAX_BODY = 2 * 1024 * 1024
NO_MATCH = "资料里没有找到相关内容。"
_REASONS = {200: "OK", 201: "Created", 302: "Found", 400: "Bad Request", 401: "Unauthorized", 402: "Payment Required",
            403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed", 409: "Conflict", 413: "Content Too Large",
            429: "Too Many Requests", 500: "Internal Server Error", 502: "Bad Gateway", 503: "Service Unavailable"}


class Request:
    def __init__(self, environ):
        self.environ = environ
        self.method = environ["REQUEST_METHOD"]
        self.path = environ.get("PATH_INFO", "/").rstrip("/") or "/"
        self.query = dict(parse_qsl(environ.get("QUERY_STRING", "")))
        self.ip = environ.get("HTTP_X_REAL_IP") or environ.get("REMOTE_ADDR", "")
        proto = environ.get("HTTP_X_FORWARDED_PROTO") or environ.get("wsgi.url_scheme", "http")
        self.secure = proto == "https"
        self.origin = f"{proto}://{environ.get('HTTP_HOST', '')}"
        try:
            self.cookies = {k: v.value for k, v in SimpleCookie(environ.get("HTTP_COOKIE", "")).items()}
        except CookieError:
            self.cookies = {}
        header = environ.get("HTTP_AUTHORIZATION", "")
        self.key = header[7:].strip() if header[:7].lower() == "bearer " else None
        self.headers = []

    def cookie_name(self, name):
        return ("__Host-" if self.secure else "") + name

    def set_cookie(self, name, value, seconds):
        self.headers.append(("Set-Cookie", f"{self.cookie_name(name)}={value}; Path=/; HttpOnly; SameSite=Lax; "
                                           f"Max-Age={seconds}" + ("; Secure" if self.secure else "")))

    @property
    def session(self):
        return self.cookies.get(self.cookie_name("session"))

    def json(self):
        try:
            length = int(self.environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            raise HTTPError(400, "请求无效") from None
        if length > MAX_BODY:
            raise HTTPError(413, "请求内容太大")
        try:
            body = json.loads(self.environ["wsgi.input"].read(length) if length > 0 else b"{}")
        except ValueError:
            raise HTTPError(400, "请求内容必须是 JSON") from None
        if not isinstance(body, dict):
            raise HTTPError(400, "请求内容必须是 JSON 对象")
        return body

    def user(self, db, *, allow_key=False):
        if self.key and allow_key:
            user = auth.key_user(db, self.key)
            if not user:
                raise HTTPError(401, "API 密钥无效")
            return user
        user = auth.session_user(db, self.session)
        if not user:
            raise HTTPError(401, "请先登录")
        return user


def _redirect(location):
    return 302, {"location": location}


# --- account

def config(req):
    return {"d1v": bool(auth.d1v_redirect_uri(req.origin)), "email": bool(os.environ.get("RESEND_API_KEY")),
            "hybrid": store.hybrid_available(), "model": bool(os.environ.get("KNOWLEDGE_CHAT_MODEL")),
            "plans": plans.PLANS,
            "billing": {**plans.PRO_PRICE, "live": billing.live()} if billing.enabled() else None}


def email_start(req):
    with connect() as db:
        auth.send_code(db, req.json().get("email"), req.ip)
    return {"ok": True}


def email_verify(req):
    body = req.json()
    with connect() as db:
        user = auth.verify_code(db, body.get("email"), body.get("code"), req.ip)
        req.set_cookie("session", auth.start_session(db, user), auth.SESSION_DAYS * 86400)
    return {"ok": True}


def _login_error(error):
    if isinstance(error, UpstreamError):
        traceback.print_exc()
    message = str(error) if isinstance(error, HTTPError) else "d1v 登录失败，请稍后再试"
    return _redirect("/login?error=" + quote(message))


def d1v_start(req):
    try:
        with connect() as db:
            state, url = auth.begin_d1v(db, req.origin, req.ip)
    except (HTTPError, UpstreamError) as error:
        return _login_error(error)
    req.set_cookie("oauth", state, 600)
    return _redirect(url)


def d1v_callback(req):
    try:
        with connect() as db:
            user = auth.finish_d1v(db, req.origin, req.query, req.cookies.get(req.cookie_name("oauth")))
            token = auth.start_session(db, user)
    except (HTTPError, UpstreamError) as error:
        req.set_cookie("oauth", "", 0)
        return _login_error(error)
    req.set_cookie("oauth", "", 0)
    req.set_cookie("session", token, auth.SESSION_DAYS * 86400)
    return _redirect("/app")


def logout(req):
    with connect() as db:
        auth.end_session(db, req.session)
    req.set_cookie("session", "", 0)
    return {"ok": True}


def me(req):
    with connect() as db:
        user = req.user(db)
    if req.method == "GET":
        billing.settle(user)
    with connect() as db:
        if req.method == "GET":
            return plans.overview(db, user)
        db.execute("DELETE FROM users WHERE id=%s", (user,))
    req.set_cookie("session", "", 0)
    return {"ok": True}


def keys(req):
    with connect() as db:
        user = req.user(db)
        if req.method == "POST":
            return 201, {"key": auth.create_key(db, user, req.json().get("name"))}
        rows = db.execute("""SELECT id,name,hint,created_at,last_used_at FROM api_keys
                             WHERE user_id=%s ORDER BY created_at""", (user,)).fetchall()
    return {"keys": [{"id": str(r[0]), "name": r[1], "hint": r[2], "created_at": r[3].isoformat(),
                      "last_used_at": r[4] and r[4].isoformat()} for r in rows]}


def key(req, key_id):
    with connect() as db:
        user = req.user(db)
        if not db.execute("DELETE FROM api_keys WHERE id=%s AND user_id=%s RETURNING 1",
                          (store._uuid(key_id), user)).fetchone():
            raise HTTPError(404, "没有找到这个密钥")
    return {"ok": True}


# --- knowledge bases

def bases(req):
    with connect() as db:
        user = req.user(db, allow_key=True)
        if req.method == "POST":
            return 201, store.create_base(db, user, req.json().get("name"))
        found = store.list_bases(db, user)
        if not found:  # a new user starts with somewhere to put things
            try:
                store.create_base(db, user, "我的知识库")
            except HTTPError:  # another tab was first
                pass
            found = store.list_bases(db, user)
        return {"knowledge_bases": found}


def base(req, base_id):
    with connect() as db:
        owned = store.owned_base(db, req.user(db, allow_key=True), base_id)
        if req.method == "PATCH":
            return store.rename_base(db, owned, req.json().get("name"))
        store.delete_base(db, owned)
    return {"ok": True}


def documents(req, base_id):
    with connect() as db:
        user = req.user(db, allow_key=True)
        owned = store.owned_base(db, user, base_id)
        if req.method == "GET":
            return {"documents": store.list_documents(db, owned)}
        limit(db, f"upload:{user}", 300, 3600)
        body = req.json()
        upload = store.Upload(db, user, owned, body.get("name"), body.get("text"))
    if not upload.changed:
        return {"changed": False}
    try:
        try:
            upload.embed()
        except Exception:
            traceback.print_exc()
            raise HTTPError(502, "向量模型调用失败，请稍后再试") from None
        with connect() as db:
            upload.commit(db)
    except Exception:
        with connect() as db:
            plans.refund(db, user, "indexed_chars", len(upload.text))
        raise
    return {"changed": True}


def document(req, base_id, document_id):
    with connect() as db:
        owned = store.owned_base(db, req.user(db, allow_key=True), base_id)
        if req.method == "GET":
            return store.get_document(db, owned, document_id)
        store.delete_document(db, owned, document_id)
    return {"ok": True}


def messages(req, base_id):
    with connect() as db:
        owned = store.owned_base(db, req.user(db), base_id)
        if req.method == "DELETE":
            db.execute("DELETE FROM messages WHERE kb_id=%s", (owned,))
            return {"ok": True}
        rows = db.execute("SELECT question, answer, sources FROM messages WHERE kb_id=%s ORDER BY id DESC LIMIT 30",
                          (owned,)).fetchall()
    return {"messages": [{"question": q, "answer": a, "sources": s} for q, a, s in reversed(rows)]}


class Query:
    """One question: validated, metered and retrieved. No connection stays open during model calls."""

    def __init__(self, req, base_id, *, asking):
        body = req.json()
        self.question, self.previous = body.get("question"), body.get("previous")
        self.limit, mode = body.get("limit", 5), body.get("mode")
        if not isinstance(self.question, str) or not self.question.strip() or len(self.question) > 2000 \
                or not store.storable(self.question):
            raise HTTPError(400, "问题需要 1 到 2000 个字符")
        if self.previous is not None and (not isinstance(self.previous, str) or len(self.previous) > 2000):
            raise HTTPError(400, "previous 需要是 2000 字符以内的文本")
        if type(self.limit) is not int or not 1 <= self.limit <= 20:
            raise HTTPError(400, "limit 需要是 1 到 20 的整数")
        self.stream = body.get("stream", False)
        if mode not in (None, "fast", "hybrid") or not isinstance(self.stream, bool):
            raise HTTPError(400, "mode 或 stream 无效")
        hybrid = store.hybrid_available() if mode is None else mode == "hybrid"
        if hybrid and not store.hybrid_available():
            raise HTTPError(400, "服务没有配置智能检索，只能使用 fast 模式")
        self.generate = asking and bool(os.environ.get("KNOWLEDGE_CHAT_MODEL"))
        self.charged = False
        with connect() as db:
            self.user = req.user(db, allow_key=True)
            self.base = store.owned_base(db, self.user, base_id)
            limit(db, f"query:{self.user}", 60, 60)
            if hybrid or self.generate:  # anything that calls a model counts once
                plans.reserve(db, self.user, "questions", 1, plans.PLANS[plans.plan_of(db, self.user)]["questions"],
                              "本月问答次数已用完")
                self.charged = True
        self.keep = asking and not req.key
        try:
            meaning = store.understand(self.question, self.previous) if hybrid else None
            self.phrases = meaning["phrases"] if meaning else []
            with connect() as db:
                self.hits = store.search(db, self.base, self.question, self.limit, meaning)
        except BaseException:
            self.refund()
            raise
        self.sources, self.evidence = store.evidence_for(self.hits)
        self.generate = self.generate and bool(self.sources)
        if not meaning and not self.generate:
            self.refund()

    def refund(self):
        if self.charged:
            self.charged = False
            with connect() as db:
                plans.refund(db, self.user, "questions", 1)

    @property
    def prompt(self):
        return f"（上一个问题：{self.previous}）\n{self.question}" if self.previous else self.question

    @property
    def fallback(self):
        return self.evidence if self.sources else NO_MATCH

    def save(self, answer):
        if self.keep and store.storable(answer):
            with connect() as db:
                # The knowledge base may have been deleted while the answer was generated.
                db.execute("""INSERT INTO messages(kb_id,question,answer,sources)
                              SELECT id,%s,%s,%s FROM knowledge_bases WHERE id=%s""",
                           (self.question, answer, Jsonb(self.sources), self.base))


def search(req, base_id):
    query = Query(req, base_id, asking=False)
    return {"hits": query.hits, "phrases": query.phrases}


def ask(req, base_id):
    query = Query(req, base_id, asking=True)
    if query.stream:
        return _events(query)
    answer = query.fallback
    if query.generate:
        try:
            answer = store.provider().complete(query.prompt, query.evidence)
        except Exception:
            traceback.print_exc()
            query.refund()
            raise HTTPError(502, "回答生成失败，请稍后再试") from None
    query.save(answer)
    return {"answer": answer, "sources": query.sources, "phrases": query.phrases}


def _events(query):
    def event(name, data):
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()

    parts = []
    try:
        yield event("sources", {"sources": query.sources, "phrases": query.phrases})
        for delta in store.provider().stream(query.prompt, query.evidence) if query.generate else (query.fallback,):
            parts.append(delta)
            yield event("text", delta)
        query.save("".join(parts))
        yield event("done", {})
    except Exception:
        traceback.print_exc()
        if not parts:
            query.refund()
        yield event("error", "回答生成失败，请稍后再试")


# --- billing

def checkout(req):
    with connect() as db:
        user = req.user(db)
    return billing.checkout(user, req.origin)


_ID = r"([0-9a-f-]{36})"
ROUTES = [(re.compile(pattern + r"\Z"), methods, handler) for pattern, methods, handler in [
    (r"/api/config", ("GET",), config),
    (r"/api/auth/email/start", ("POST",), email_start),
    (r"/api/auth/email/verify", ("POST",), email_verify),
    (r"/api/auth/logout", ("POST",), logout),
    (r"/api/auth/d1v", ("GET",), d1v_start),
    (auth.CALLBACK_PATH, ("GET",), d1v_callback),
    (r"/api/billing/checkout", ("POST",), checkout),
    (r"/api/me", ("GET", "DELETE"), me),
    (r"/api/keys", ("GET", "POST"), keys),
    (rf"/api/keys/{_ID}", ("DELETE",), key),
    (r"/api/kbs", ("GET", "POST"), bases),
    (rf"/api/kbs/{_ID}", ("PATCH", "DELETE"), base),
    (rf"/api/kbs/{_ID}/documents", ("GET", "PUT"), documents),
    (rf"/api/kbs/{_ID}/documents/{_ID}", ("GET", "DELETE"), document),
    (rf"/api/kbs/{_ID}/messages", ("GET", "DELETE"), messages),
    (rf"/api/kbs/{_ID}/search", ("POST",), search),
    (rf"/api/kbs/{_ID}/ask", ("POST",), ask),
]]


def _dispatch(req):
    for pattern, methods, handler in ROUTES:
        match = pattern.match(req.path)
        if match:
            if req.method not in methods:
                raise HTTPError(405, "不支持这个请求方法")
            # Cookies are only honoured for writes that come from our own pages.
            if req.method != "GET" and not req.key and req.environ.get("HTTP_ORIGIN") != req.origin:
                raise HTTPError(403, "请求来源无效")
            return handler(req, *match.groups())
    raise HTTPError(404, "没有找到")


def app(environ, start_response):
    req = Request(environ)
    status = 200
    try:
        result = _dispatch(req)
        if isinstance(result, tuple):
            status, result = result
    except HTTPError as error:
        status, result = error.status, {"error": str(error)}
    except UpstreamError:
        traceback.print_exc()
        status, result = 502, {"error": "外部服务暂时不可用，请稍后再试"}
    except psycopg.OperationalError:
        traceback.print_exc()
        status, result = 503, {"error": "数据库暂时不可用，请稍后再试"}
    except Exception:
        traceback.print_exc()
        status, result = 500, {"error": "服务出错了，请稍后再试"}
    line = f"{status} {_REASONS[status]}"
    headers = [("Cache-Control", "no-store"), *req.headers]
    if status == 302:
        start_response(line, [("Location", result["location"]), ("Content-Length", "0"), *headers])
        return [b""]
    if isinstance(result, dict):
        payload = json.dumps(result, ensure_ascii=False).encode()
        start_response(line, [("Content-Type", "application/json; charset=utf-8"),
                              ("Content-Length", str(len(payload))), *headers])
        return [payload]
    start_response(line, [("Content-Type", "text/event-stream; charset=utf-8"), *headers])
    return result
