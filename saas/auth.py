"""Email one-time codes (Resend), Sign in with d1v (OpenID Connect), sessions and API keys."""
import base64
import hashlib
import hmac
import os
import re
import secrets
import traceback
from urllib.parse import quote, urlencode

from saas.db import limit, prune
from saas.errors import HTTPError
from saas.http import UpstreamError, call

SESSION_DAYS = 30
CODE_MINUTES = 10
CALLBACK_PATH = "/api/auth/d1v/callback"  # the path d1v registers for every project
_EMAIL = re.compile(r"[^\s@<>\"',;:()\[\]\\]{1,64}@[a-z0-9-]+(\.[a-z0-9-]+)+", re.ASCII)
_metadata = None


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def normalize_email(value):
    email = value.strip().lower() if isinstance(value, str) else ""
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise HTTPError(400, "请输入有效的邮箱地址")
    return email


# --- sessions and API keys

def start_session(db, user_id):
    token = secrets.token_urlsafe(32)
    db.execute("INSERT INTO sessions VALUES(%s, %s, now() + make_interval(days => %s))",
               (digest(token), user_id, SESSION_DAYS))
    return token


def session_user(db, token):
    row = token and db.execute("SELECT user_id FROM sessions WHERE hash=%s AND expires_at>now()",
                               (digest(token),)).fetchone()
    return row and row[0]


def end_session(db, token):
    if token:
        db.execute("DELETE FROM sessions WHERE hash=%s", (digest(token),))


def create_key(db, user_id, name):
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
        raise HTTPError(400, "密钥名称需要 1 到 60 个字符")
    with db.transaction():
        db.execute("SELECT 1 FROM users WHERE id=%s FOR UPDATE", (user_id,))
        if db.execute("SELECT count(*) FROM api_keys WHERE user_id=%s", (user_id,)).fetchone()[0] >= 10:
            raise HTTPError(400, "最多创建 10 个 API 密钥")
        key = "kb_" + secrets.token_urlsafe(32)
        db.execute("INSERT INTO api_keys(user_id,name,hint,hash) VALUES(%s,%s,%s,%s)",
                   (user_id, name.strip(), key[:7] + "…" + key[-4:], digest(key)))
    return key


def key_user(db, key):
    row = db.execute("UPDATE api_keys SET last_used_at=now() WHERE hash=%s RETURNING user_id", (digest(key),)).fetchone()
    return row and row[0]


# --- email codes

def _send_code(email, code):
    key, sender = os.environ.get("RESEND_API_KEY"), os.environ.get("RESEND_FROM_EMAIL")
    if not key or not sender:
        raise HTTPError(503, "邮箱登录还没有配置")
    base = os.environ.get("RESEND_BASE_URL") or "https://api.resend.com"
    call(base + "/emails", headers={"Authorization": "Bearer " + key}, body={
        "from": sender if "<" in sender else f"知识库 <{sender}>",
        "to": [email],
        "subject": f"登录验证码：{code}",
        "text": f"你的登录验证码是 {code}，{CODE_MINUTES} 分钟内有效。\n\n如果不是你本人操作，请忽略这封邮件。不要把验证码告诉任何人。",
    })


def send_code(db, raw_email, ip):
    email = normalize_email(raw_email)
    limit(db, f"code-ip:{ip}", 20, 3600)
    limit(db, f"code-gap:{email}", 1, 60, "验证码已发送，请 1 分钟后再重新获取")
    limit(db, f"code-hour:{email}", 5, 3600)
    prune(db)
    code, salt = f"{secrets.randbelow(10**6):06d}", secrets.token_hex(16)
    db.execute("""INSERT INTO login_codes VALUES(%s,%s,%s,0,now()+make_interval(mins => %s))
                  ON CONFLICT(email) DO UPDATE SET salt=excluded.salt, hash=excluded.hash,
                  attempts=0, expires_at=excluded.expires_at""", (email, salt, digest(salt + code), CODE_MINUTES))
    try:
        _send_code(email, code)
    except UpstreamError:
        traceback.print_exc()
        db.execute("DELETE FROM login_codes WHERE email=%s", (email,))
        db.execute("DELETE FROM rate_limits WHERE key=%s", (f"code-gap:{email}",))
        raise HTTPError(502, "验证码发送失败，请稍后再试") from None


def verify_code(db, raw_email, code, ip):
    email = normalize_email(raw_email)
    limit(db, f"verify-ip:{ip}", 60, 3600)
    # Count the attempt before comparing, so parallel guesses cannot exceed the limit.
    row = db.execute("""UPDATE login_codes SET attempts=attempts+1
                        WHERE email=%s AND expires_at>now() AND attempts<5 RETURNING salt, hash""", (email,)).fetchone()
    code = code.strip() if isinstance(code, str) else ""
    if not row or not hmac.compare_digest(digest(row[0] + code), row[1]):
        raise HTTPError(400, "验证码不正确或已过期")
    if not db.execute("DELETE FROM login_codes WHERE email=%s AND hash=%s RETURNING 1", (email, row[1])).fetchone():
        raise HTTPError(400, "验证码不正确或已过期")
    return db.execute("""INSERT INTO users(email) VALUES(%s)
                         ON CONFLICT(email) DO UPDATE SET email=excluded.email RETURNING id""", (email,)).fetchone()[0]


# --- Sign in with d1v

def d1v_redirect_uri(origin):
    """The callback URL for an origin registered with d1v, else None."""
    allowed = [o.strip().rstrip("/") for o in os.environ.get("D1V_OAUTH_APP_ORIGINS", "").split(",")]
    if origin not in allowed or not os.environ.get("D1V_OAUTH_CLIENT_ID"):
        return None
    return origin + CALLBACK_PATH


def _discover():
    global _metadata
    if _metadata is None:
        issuer = os.environ["D1V_OAUTH_ISSUER"].rstrip("/")
        found = call(issuer + "/.well-known/openid-configuration")
        if found.get("issuer", "").rstrip("/") != issuer:
            raise UpstreamError("issuer mismatch in OpenID configuration")
        _metadata = found
    return _metadata


def begin_d1v(db, origin, ip):
    redirect_uri = d1v_redirect_uri(origin)
    if not redirect_uri:
        raise HTTPError(400, "当前域名没有开通 d1v 登录")
    limit(db, f"oauth-ip:{ip}", 60, 3600)
    state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    endpoint = _discover()["authorization_endpoint"]
    db.execute("INSERT INTO oauth_states VALUES(%s,%s,now()+interval '10 minutes')", (digest(state), verifier))
    query = urlencode({"response_type": "code", "client_id": os.environ["D1V_OAUTH_CLIENT_ID"],
                       "redirect_uri": redirect_uri, "scope": "openid profile email", "state": state,
                       "code_challenge": challenge, "code_challenge_method": "S256"})
    return state, endpoint + ("&" if "?" in endpoint else "?") + query


def finish_d1v(db, origin, query, cookie_state):
    state, code = query.get("state", ""), query.get("code", "")
    # The cookie ties the callback to the browser that started it (login CSRF).
    if not state or not cookie_state or not hmac.compare_digest(state.encode(), cookie_state.encode()):
        raise HTTPError(400, "登录已过期，请重新登录")
    row = db.execute("DELETE FROM oauth_states WHERE hash=%s AND expires_at>now() RETURNING verifier",
                     (digest(state),)).fetchone()
    if not row or not code:
        raise HTTPError(400, "登录已取消或已过期，请重新登录")
    metadata = _discover()
    client, secret = os.environ["D1V_OAUTH_CLIENT_ID"], os.environ["D1V_OAUTH_CLIENT_SECRET"]
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": d1v_redirect_uri(origin),
            "code_verifier": row[0], "client_id": client}
    headers = {}
    if "client_secret_post" in metadata.get("token_endpoint_auth_methods_supported", ["client_secret_basic"]):
        form["client_secret"] = secret
    else:
        basic = f"{quote(client, safe='')}:{quote(secret, safe='')}".encode()
        headers["Authorization"] = "Basic " + base64.b64encode(basic).decode()
    token = call(metadata["token_endpoint"], headers=headers, form=urlencode(form))
    # Identity is read from the issuer over TLS with the fresh token, so no local JWT validation is needed.
    claims = call(metadata["userinfo_endpoint"], headers={"Authorization": "Bearer " + str(token.get("access_token"))})
    return _d1v_user(db, claims)


def _d1v_user(db, claims):
    subject = claims.get("sub")
    if not isinstance(subject, (str, int)) or not str(subject):
        raise UpstreamError("userinfo has no sub")
    subject = str(subject)
    row = db.execute("SELECT id FROM users WHERE d1v_sub=%s", (subject,)).fetchone()
    if row:
        return row[0]
    # Only a verified address may join an account that was created by email code.
    if claims.get("email_verified") is not True:
        raise HTTPError(403, "你的 d1v 账号没有已验证的邮箱，请改用邮箱验证码登录")
    email = normalize_email(claims.get("email"))
    row = db.execute("""INSERT INTO users(email,d1v_sub) VALUES(%s,%s)
                        ON CONFLICT(email) DO UPDATE SET d1v_sub=excluded.d1v_sub WHERE users.d1v_sub IS NULL
                        RETURNING id""", (email, subject)).fetchone()
    if not row:
        raise HTTPError(409, "这个邮箱已经关联了另一个 d1v 账号")
    return row[0]
