"""Needs Postgres with pgvector: TEST_DATABASE_URL=postgresql://... (tables are wiped)."""
import base64
import hashlib
import json
import os
import re
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from unittest import mock
from urllib.parse import parse_qs, parse_qsl, urlsplit

URL = os.environ.get("TEST_DATABASE_URL")
HOST = "https://kb.test"


class Upstream(BaseHTTPRequestHandler):
    """Resend, the d1v issuer, d1v Pay and an OpenAI-compatible model in one."""
    mails, codes, claims, fail, asked, links, payments, price = [], {}, {}, set(), [], [], [], {}

    def log_message(self, *args):
        pass

    def reply(self, body, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def do_GET(self):
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path == "/.well-known/openid-configuration":
            return self.reply({"issuer": base, "authorization_endpoint": base + "/authorize", "token_endpoint": base + "/token",
                               "userinfo_endpoint": base + "/userinfo",
                               "token_endpoint_auth_methods_supported": ["client_secret_post"]})
        if self.path == "/userinfo" and self.headers["Authorization"] == "Bearer access":
            return self.reply(self.claims)
        if self.path.startswith("/pay/transactions?") and self.headers["Authorization"] == "Bearer hub_test":
            return self.reply(self.payments)
        self.reply({}, 401)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        kind = self.path.split("/")[-1]
        if kind in self.fail:
            return self.reply({}, 500)
        if kind == "token":
            form = dict(parse_qsl(raw.decode()))
            challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
            ok = self.codes.pop(form["code"], None) == (challenge, form["redirect_uri"]) and form["client_secret"] == "secret"
            return self.reply({"access_token": "access"} if ok else {}, 200 if ok else 400)
        body = json.loads(raw)
        if kind == "emails":
            self.mails.append(body)
            return self.reply({"id": "1"})
        if kind == "create-payment-link":
            self.links.append(body)
            return self.reply({"url": "https://checkout.test/x", "price": self.price})
        if body["model"] == "rewrite":
            if "rewrite" in self.fail:
                return self.reply({}, 500)
            self.asked.append(body["messages"][1]["content"])
            return self.reply({"choices": [{"message": {"content": "1. 退款到账\n- 退款\n\n退款"}}]})
        if kind == "embeddings":
            return self.reply({"data": [{"index": i, "embedding": [1, 0.1] if re.search("退款|钱", t) else [0, 1]}
                                        for i, t in enumerate(body["input"])]})
        self.asked.append(body["messages"][1]["content"])
        if body["stream"]:
            return self.reply(b'data: {"choices":[{"delta":{"content":"ok [1]"}}]}\n\ndata: [DONE]\n\n')
        self.reply({"choices": [{"message": {"content": "ok [1]"}}]})


class Client:
    def __init__(self, ip="1.1.1.1"):
        self.cookies, self.ip, self.headers = {}, ip, {}

    def __call__(self, method, path, body=None, key=None, origin=HOST):
        from saas.web import app
        raw = b"" if body is None else json.dumps(body).encode()
        split = urlsplit(path)
        environ = {"REQUEST_METHOD": method, "PATH_INFO": split.path, "QUERY_STRING": split.query, "HTTP_X_REAL_IP": self.ip,
                   "HTTP_X_FORWARDED_PROTO": "https", "HTTP_HOST": "kb.test", "CONTENT_LENGTH": str(len(raw)),
                   "wsgi.input": BytesIO(raw), "HTTP_COOKIE": "; ".join(f"{k}={v}" for k, v in self.cookies.items())}
        if origin:
            environ["HTTP_ORIGIN"] = origin
        if key:
            environ["HTTP_AUTHORIZATION"] = "Bearer " + key
        seen = []
        payload = b"".join(app(environ, lambda status, headers: seen.extend((int(status[:3]), headers)))).decode()
        status, headers = seen
        self.headers = dict(headers)
        for name, value in headers:
            if name == "Set-Cookie":
                self.last_cookie = value
                k, v = value.split(";")[0].split("=", 1)
                self.cookies[k] = v
        return status, json.loads(payload) if payload.startswith("{") else payload

    def login(self, email):
        status, body = self("POST", "/api/auth/email/start", {"email": email})
        assert status == 200, body
        code = re.search(r"\d{6}", Upstream.mails[-1]["text"]).group()
        status, body = self("POST", "/api/auth/email/verify", {"email": email, "code": code})
        assert status == 200, body
        return self


@unittest.skipUnless(URL, "TEST_DATABASE_URL is not set")
class SaasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.env = {"DATABASE_URL": URL, "RESEND_API_KEY": "k", "RESEND_FROM_EMAIL": "a@b.test", "RESEND_BASE_URL": base,
                   "D1V_OAUTH_ISSUER": base, "D1V_OAUTH_CLIENT_ID": "client", "D1V_OAUTH_CLIENT_SECRET": "secret",
                   "D1V_OAUTH_APP_ORIGINS": "https://other.test," + HOST, "KNOWLEDGE_REWRITE_MODEL": "",
                   "PAY_BASE_URL": base + "/pay", "PAY_TEST_API_TOKEN": "hub_test", "BILLING_PRODUCT_ID": "prod", "BILLING_MODE": "",
                   "KNOWLEDGE_API_BASE": base + "/v1", "KNOWLEDGE_CHAT_MODEL": "chat", "KNOWLEDGE_EMBED_MODEL": "embed"}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        patcher = mock.patch.dict(os.environ, self.env)
        patcher.start()
        self.addCleanup(patcher.stop)
        from saas import auth, db
        auth._metadata = None
        self.connect = db.connect
        with db.connect() as conn:
            conn.execute("TRUNCATE users, login_codes, oauth_states, rate_limits CASCADE")
        for store in (Upstream.mails, Upstream.codes, Upstream.claims, Upstream.fail, Upstream.asked,
                      Upstream.links, Upstream.payments, Upstream.price):
            store.clear()

    def sql(self, query, *args):
        with self.connect() as db:
            cursor = db.execute(query, args)
            return cursor.fetchall() if cursor.description else None

    def quiet(self):
        return mock.patch("traceback.print_exc")

    def base(self, client, name="kb", docs=()):
        status, body = client("POST", "/api/kbs", {"name": name})
        self.assertEqual(status, 201, body)
        path = f"/api/kbs/{body['id']}"
        for doc, text in docs:
            self.assertEqual(client("PUT", path + "/documents", {"name": doc, "text": text}), (200, {"changed": True}))
        return path

    # --- email login

    def test_email_login_and_logout(self):
        client = Client().login(" User@Example.com ")
        self.assertRegex(client.last_cookie, r"^__Host-session=.+; Path=/; HttpOnly; SameSite=Lax; Max-Age=\d+; Secure$")
        self.assertEqual(client("GET", "/api/me")[1]["email"], "user@example.com")
        old = dict(client.cookies)
        client("POST", "/api/auth/logout")
        client.cookies = old
        self.assertEqual(client("GET", "/api/me")[0], 401)

    def test_code_is_single_use_limited_and_expires(self):
        client = Client()
        client("POST", "/api/auth/email/start", {"email": "a@b.co"})
        code = re.search(r"\d{6}", Upstream.mails[-1]["text"]).group()
        wrong = f"{(int(code) + 1) % 10**6:06d}"
        self.assertEqual(client("POST", "/api/auth/email/start", {"email": "A@b.co"})[0], 429)
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda _: Client()("POST", "/api/auth/email/verify", {"email": "a@b.co", "code": wrong})[0], range(8)))
        self.assertEqual(set(results), {400})
        self.assertEqual(client("POST", "/api/auth/email/verify", {"email": "a@b.co", "code": code})[0], 400)  # locked
        self.sql("DELETE FROM rate_limits")
        client.login("a@b.co")
        code = re.search(r"\d{6}", Upstream.mails[-1]["text"]).group()
        self.assertEqual(client("POST", "/api/auth/email/verify", {"email": "a@b.co", "code": code})[0], 400)  # used
        self.sql("DELETE FROM rate_limits")
        client("POST", "/api/auth/email/start", {"email": "a@b.co"})
        self.sql("UPDATE login_codes SET expires_at=now()")
        code = re.search(r"\d{6}", Upstream.mails[-1]["text"]).group()
        self.assertEqual(client("POST", "/api/auth/email/verify", {"email": "a@b.co", "code": code})[0], 400)  # expired

    def test_email_failures(self):
        for bad in (None, "", "a", "a@b", "a@b.co\nBcc: x@y.co", "a b@c.co", "<a@b.co>"):
            self.assertEqual(Client()("POST", "/api/auth/email/start", {"email": bad})[0], 400, bad)
        Upstream.fail.add("emails")
        with self.quiet():
            self.assertEqual(Client()("POST", "/api/auth/email/start", {"email": "a@b.co"})[0], 502)
        Upstream.fail.clear()
        self.assertEqual(Client()("POST", "/api/auth/email/start", {"email": "a@b.co"})[0], 200)  # may retry at once

    # --- d1v login

    def d1v(self, client, **claims):
        Upstream.claims.clear()
        Upstream.claims.update(claims)
        self.assertEqual(client("GET", "/api/auth/d1v")[0], 302)
        query = {k: v[0] for k, v in parse_qs(urlsplit(client.headers["Location"]).query).items()}
        self.assertEqual(query["redirect_uri"], HOST + "/api/auth/d1v/callback")
        Upstream.codes["c"] = (query["code_challenge"], query["redirect_uri"])
        return f"/api/auth/d1v/callback?code=c&state={query['state']}"

    def test_d1v_login_links_only_verified_email(self):
        Client().login("a@b.co")
        client = Client()
        client("GET", self.d1v(client, sub="1", email="a@b.co", email_verified=False))
        self.assertTrue(client.headers["Location"].startswith("/login?error="))
        self.assertEqual(client("GET", "/api/me")[0], 401)
        client("GET", self.d1v(client, sub="1", email="A@b.co", email_verified=True))
        self.assertEqual(client.headers["Location"], "/app")
        self.assertEqual(client("GET", "/api/me")[1]["d1v"], True)
        self.assertEqual(self.sql("SELECT count(*) FROM users"), [(1,)])
        other = Client()
        other("GET", self.d1v(other, sub="2", email="a@b.co", email_verified=True))  # same address, other account
        self.assertEqual(other("GET", "/api/me")[0], 401)
        client = Client()
        client("GET", self.d1v(client, sub="1", email="new@b.co", email_verified=True))  # address changed at d1v
        self.assertEqual(client("GET", "/api/me")[1]["email"], "a@b.co")

    def test_d1v_state_is_bound_to_browser_and_single_use(self):
        client, victim = Client(), Client()
        path = self.d1v(client, sub="1", email="a@b.co", email_verified=True)
        victim("GET", path)
        self.assertEqual(victim("GET", "/api/me")[0], 401)
        saved = dict(client.cookies)
        client("GET", path)
        self.assertEqual(client("GET", "/api/me")[0], 200)
        client.cookies = saved
        client("GET", path)
        self.assertEqual(client("GET", "/api/me")[0], 401)

    # --- isolation

    def test_tenants_are_isolated(self):
        alice, bob = Client().login("alice@b.co"), Client().login("bob@b.co")
        path = self.base(alice, docs=[("退款", "退款三天到账")])
        document = alice("GET", path + "/documents")[1]["documents"][0]["id"]
        key = alice("POST", "/api/keys", {"name": "k"})[1]["key"]
        key_id = alice("GET", "/api/keys")[1]["keys"][0]["id"]
        own = self.base(bob)
        for method, target, body in [
                ("PATCH", path, {"name": "stolen"}), ("GET", path + "/documents", None), ("PUT", path + "/documents", {"name": "x", "text": "y"}),
                ("GET", f"{path}/documents/{document}", None), ("DELETE", f"{path}/documents/{document}", None),
                ("GET", f"{own}/documents/{document}", None), ("DELETE", f"{own}/documents/{document}", None),
                ("POST", path + "/search", {"question": "退款"}), ("POST", path + "/ask", {"question": "退款"}),
                ("GET", path + "/messages", None), ("DELETE", path + "/messages", None), ("DELETE", path, None), ("DELETE", f"/api/keys/{key_id}", None)]:
            self.assertEqual(bob(method, target, body)[0], 404, (method, target))
            self.assertEqual(Client()(method, target, body)[0], 401, (method, target))
        self.assertEqual(bob("POST", own + "/search", {"question": "退款"})[1]["hits"], [])
        self.assertEqual(len(alice("POST", path + "/search", {"question": "退款"})[1]["hits"]), 1)
        # A key reaches its owner's data only, and never account management.
        self.assertEqual(Client()("POST", path + "/search", {"question": "退款"}, key=key, origin=None)[0], 200)
        self.assertEqual(Client()("POST", own + "/search", {"question": "退款"}, key=key)[0], 404)
        for method, target in (("GET", "/api/me"), ("DELETE", "/api/me"), ("GET", "/api/keys"), ("GET", path + "/messages"),
                               ("POST", "/api/billing/checkout")):
            self.assertEqual(Client()(method, target, key=key)[0], 401)
        alice("DELETE", f"/api/keys/{key_id}")
        self.assertEqual(Client()("GET", "/api/kbs", key=key)[0], 401)
        self.assertNotIn(key, str(self.sql("SELECT * FROM api_keys")))

    def test_cross_site_writes_are_rejected(self):
        client = Client().login("a@b.co")
        for origin in ("https://evil.test", None, "null"):
            self.assertEqual(client("DELETE", "/api/me", origin=origin)[0], 403)
        self.assertEqual(client("GET", "/api/me")[0], 200)

    def test_account_deletion_removes_everything(self):
        client = Client().login("a@b.co")
        self.base(client, docs=[("a", "退款")])
        client("POST", "/api/keys", {"name": "k"})
        self.assertEqual(client("DELETE", "/api/me")[0], 200)
        for table in ("users", "sessions", "api_keys", "knowledge_bases", "documents", "chunks", "usage"):
            self.assertEqual(self.sql(f"SELECT count(*) FROM {table}"), [(0,)], table)

    # --- documents and retrieval

    def test_retrieval_modes(self):
        client = Client().login("a@b.co")
        text = "工作日退款会在 3 天内到账。"
        path = self.base(client, docs=[("售后", text), ("配送", "今天下单，明天送达的地区。SKU123 除外")])
        find = lambda q, mode: [h["source"] for h in client("POST", path + "/search", {"question": q, "mode": mode})[1]["hits"]]
        self.assertEqual(find("退款多久", "fast"), ["售后"])
        self.assertEqual(find("sku123", "fast"), ["配送"])
        self.assertEqual(find("我的钱何时回来", "fast"), [])
        self.assertEqual(find("我的钱何时回来", "hybrid"), ["售后"])
        self.assertEqual(find("'\\:* | ) \"", "fast"), [])
        hit = client("POST", path + "/search", {"question": "退款", "mode": "fast"})[1]["hits"][0]
        self.assertEqual((hit["start"], hit["end"], hit["text"]), (0, len(text), text))

    def test_replace_offsets_and_failed_embedding(self):
        client = Client().login("a@b.co")
        path = self.base(client)
        long = "甲乙丙丁。" * 700 + "UNIQ42"
        put = lambda text: client("PUT", path + "/documents", {"name": "it's 'a' \\ 名", "text": text})
        self.assertEqual(put(long), (200, {"changed": True}))
        self.assertEqual(put(long), (200, {"changed": False}))
        hit = client("POST", path + "/search", {"question": "uniq42", "mode": "fast"})[1]["hits"][0]
        self.assertEqual(long[hit["start"]:hit["end"]], hit["text"])
        Upstream.fail.add("embeddings")
        used = self.sql("SELECT indexed_chars FROM usage")
        with self.quiet():
            self.assertEqual(put("new")[0], 502)
        Upstream.fail.clear()
        self.assertEqual(self.sql("SELECT indexed_chars FROM usage"), used)
        self.assertEqual(self.sql("SELECT chars FROM documents"), [(len(long),)])
        self.assertEqual(put("new"), (200, {"changed": True}))
        self.assertEqual(self.sql("SELECT count(*) FROM chunks"), [(1,)])
        for bad in ("", " ", None, "a\0b", "\ud800", "x" * 200_001):
            self.assertIn(put(bad)[0], (400, 413))

    def test_ask_counts_only_model_answers(self):
        client = Client().login("a@b.co")
        path = self.base(client, docs=[("售后", "退款三天到账")])
        used = lambda: client("GET", "/api/me")[1]["usage"]["questions"]
        ask = lambda q, **o: client("POST", path + "/ask", {"question": q, **o})
        status, body = ask("退款")
        self.assertEqual((status, body["answer"], body["sources"][0]["source"], used()), (200, "ok [1]", "售后", 1))
        self.assertIn("[1] 退款三天到账", Upstream.asked[-1])
        events = re.findall("event: (.*)", ask("退款", stream=True)[1])
        self.assertEqual((events, used()), (["sources", "text", "done"], 2))
        self.assertEqual((ask("zzz", mode="fast")[1]["sources"], used()), ([], 2))  # no model was called
        self.assertEqual((client("POST", path + "/search", {"question": "退款", "mode": "fast"})[0], used()), (200, 2))
        self.assertEqual((client("POST", path + "/search", {"question": "退款", "mode": "hybrid"})[0], used()), (200, 3))
        self.sql("UPDATE usage SET questions=2")
        Upstream.fail.add("completions")
        with self.quiet():
            self.assertEqual((ask("退款")[0], used()), (502, 2))
            self.assertIn("event: error", ask("退款", stream=True)[1])
        self.assertEqual(used(), 2)

    def test_rewriting_replaces_vectors_when_there_is_no_embedding_model(self):
        with mock.patch.dict(os.environ, {"KNOWLEDGE_EMBED_MODEL": "", "KNOWLEDGE_REWRITE_MODEL": "rewrite"}):
            client = Client().login("a@b.co")
            path = self.base(client, docs=[("售后", "退款三天到账"), ("配送", "明天送达")])
            find = lambda **o: client("POST", path + "/search", {"question": "我的钱呢", **o})[1]
            self.assertEqual(find(mode="fast"), {"hits": [], "phrases": []})
            found = find(previous="怎么退货")
            self.assertEqual(([h["source"] for h in found["hits"]], found["phrases"]), (["售后"], ["退款到账", "退款"]))
            self.assertIn("怎么退货", Upstream.asked[-1])
            Upstream.fail.add("rewrite")
            with self.quiet():  # degrades to BM25 instead of failing, and is not charged
                before = client("GET", "/api/me")[1]["usage"]["questions"]
                self.assertEqual(client("POST", path + "/search", {"question": "退款"})[1]["phrases"], [])
                self.assertEqual(client("GET", "/api/me")[1]["usage"]["questions"], before)

    def test_history_is_kept_for_people_not_keys(self):
        client = Client().login("a@b.co")
        path = self.base(client, docs=[("售后", "退款三天到账")])
        client("POST", path + "/ask", {"question": "退款"})
        client("POST", path + "/ask", {"question": "退款吗", "stream": True, "previous": "退款"})
        self.assertIn("上一个问题：退款", Upstream.asked[-1])
        key = client("POST", "/api/keys", {"name": "k"})[1]["key"]
        Client()("POST", path + "/ask", {"question": "退款"}, key=key)
        history = client("GET", path + "/messages")[1]["messages"]
        self.assertEqual([(m["question"], m["answer"], m["sources"][0]["source"]) for m in history],
                         [("退款", "ok [1]", "售后"), ("退款吗", "ok [1]", "售后")])
        client("DELETE", path + "/messages")
        self.assertEqual(client("GET", path + "/messages")[1]["messages"], [])

    # --- billing

    def test_payment_is_granted_once_and_only_when_it_matches(self):
        client = Client().login("a@b.co")
        Upstream.price.update(amount="9.9", currency="usd", interval=None)
        self.assertEqual(client("POST", "/api/billing/checkout"), (200, {"url": "https://checkout.test/x"}))
        link = Upstream.links[0]
        self.assertEqual((link["productId"], link["customerEmail"]), ("prod", "a@b.co"))
        good = {"id": "t1", "status": "succeeded", "productId": "prod", "clientReferenceId": link["clientReferenceId"],
                "amount": "9.90", "currency": "usd"}

        def plan(**changes):
            self.sql("DELETE FROM rate_limits")
            Upstream.payments[:] = [{**good, **changes}]
            return client("GET", "/api/me")[1]["plan"]
        for wrong in ({"status": "pending"}, {"status": "refunded"}, {"amount": "0.10"}, {"currency": "jpy"},
                      {"productId": "other"}, {"clientReferenceId": "someone-else"}):
            self.assertEqual(plan(**wrong), "free", wrong)
        self.assertEqual(plan(), "pro")
        until = self.sql("SELECT pro_until FROM users")
        from saas import billing
        user, order = self.sql("SELECT user_id, id FROM orders")[0]
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda _: billing._grant(order, user, "t1", 30), range(5)))
        self.assertEqual(self.sql("SELECT pro_until FROM users"), until)
        client("POST", "/api/billing/checkout")  # a renewal extends the remaining time
        good["clientReferenceId"] = Upstream.links[1]["clientReferenceId"]
        plan(id="t1")  # a transaction can pay for one order only
        self.assertEqual(self.sql("SELECT pro_until FROM users"), until)
        plan(id="t2")
        self.assertEqual((self.sql("SELECT pro_until FROM users")[0][0] - until[0][0]).days, 30)

    def test_checkout_refuses_a_wrong_product_price(self):
        client = Client().login("a@b.co")
        Upstream.price.update(amount="99", currency="usd", interval=None)
        with self.quiet():
            self.assertEqual(client("POST", "/api/billing/checkout")[0], 502)
        with mock.patch.dict(os.environ, {"BILLING_PRODUCT_ID": ""}):
            self.assertEqual(client("POST", "/api/billing/checkout")[0], 503)
            self.assertIsNone(client("GET", "/api/config")[1]["billing"])

    def test_rename_knowledge_base(self):
        client, other = Client().login("a@b.co"), Client().login("c@d.co")
        path, taken = self.base(client), self.base(client, name="taken")
        self.assertEqual(client("PATCH", path, {"name": " 新名字 "}), (200, {"name": "新名字"}))
        self.assertEqual(client("PATCH", path, {"name": "taken"})[0], 409)
        self.assertEqual(client("PATCH", path, {"name": ""})[0], 400)
        self.assertEqual(other("PATCH", path, {"name": "x"})[0], 404)
        self.assertEqual([b["name"] for b in client("GET", "/api/kbs")[1]["knowledge_bases"]], ["新名字", "taken"])

    # --- quotas

    def test_quotas_hold_under_concurrency(self):
        client = Client().login("a@b.co")
        path = self.base(client, docs=[("售后", "退款三天到账")])
        self.assertEqual(client("POST", "/api/kbs", {"name": "more"})[0], 201)
        self.assertEqual(client("POST", "/api/kbs", {"name": "second"})[0], 402)
        self.sql("UPDATE usage SET questions=48")
        with ThreadPoolExecutor(6) as pool:
            codes = list(pool.map(lambda _: client("POST", path + "/ask", {"question": "退款"})[0], range(6)))
        self.assertEqual(sorted(codes), [200, 200, 402, 402, 402, 402])
        self.sql("UPDATE usage SET indexed_chars=0")
        with ThreadPoolExecutor(3) as pool:
            codes = list(pool.map(lambda i: client("PUT", path + "/documents", {"name": f"big{i}", "text": f"{i}" * 90_000})[0], range(3)))
        self.assertEqual(sorted(codes), [200, 200, 402])
        self.sql("UPDATE users SET pro_until=now()+interval '1 day'")
        self.assertEqual(client("POST", "/api/kbs", {"name": "second"})[0], 201)
        self.assertEqual(client("POST", path + "/ask", {"question": "退款"})[0], 200)
        self.sql("UPDATE users SET pro_until=now()")
        self.assertEqual(client("POST", path + "/ask", {"question": "退款"})[0], 402)
        self.assertEqual(client("POST", path + "/search", {"question": "退款", "mode": "fast"})[0], 200)  # data stays reachable


if __name__ == "__main__":
    unittest.main()
