import importlib.util
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from unittest import mock

_spec = importlib.util.spec_from_file_location("vercel_index", Path(__file__).parent.parent / "api/index.py")
api = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(api)


def call(method, path, body=None, token="s3cret"):
    raw = b"" if body is None else json.dumps(body).encode()
    environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "CONTENT_LENGTH": str(len(raw)), "wsgi.input": BytesIO(raw)}
    if token:
        environ["HTTP_AUTHORIZATION"] = "Bearer " + token
    seen = []
    chunks = list(api.app(environ, lambda status, headers: seen.append(int(status[:3]))))
    return seen[0], b"".join(chunks).decode()


class VercelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        Path(tmp.name, "退款.md").write_text("工作日退款会在 3 天内到账。", encoding="utf-8")
        env = {"API_SECRET": "s3cret", "KNOWLEDGE_DOCS_DIR": tmp.name, "KNOWLEDGE_CHAT_MODEL": "",
               "KNOWLEDGE_EMBED_MODEL": ""}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        api._databases.clear()

    def test_auth_fails_closed(self):
        self.assertEqual(call("GET", "/health", token=None)[0], 200)
        self.assertEqual(call("POST", "/search", {"question": "x"}, token=None)[0], 401)
        self.assertEqual(call("POST", "/search", {"question": "x"}, token="错")[0], 401)
        with mock.patch.dict(os.environ, {"API_SECRET": ""}):
            self.assertEqual(call("POST", "/search", {"question": "x"}, token="")[0], 503)

    def test_search_and_validation(self):
        status, body = call("POST", "/search", {"question": "退款多久到账"})
        self.assertEqual((status, json.loads(body)["hits"]),
                         (200, [{"source": "退款.md", "start": 0, "end": 15, "text": "工作日退款会在 3 天内到账。"}]))
        for bad in [{"question": ""}, {"question": "a", "limit": True}, {"question": "a", "stream": 1},
                    {"question": "a", "mode": "hybrid"}, {"question": "a", "mode": "x"}, []]:
            self.assertEqual(call("POST", "/search", bad)[0], 400)
        self.assertEqual(call("PUT", "/documents", {})[0], 405)
        self.assertEqual(call("GET", "/nope")[0], 404)

    def test_ask_and_stream(self):
        class Model(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(500 if body["model"] == "broken" else 200)
                self.end_headers()
                if self.path.endswith("/embeddings"):
                    rows = [{"index": i, "embedding": [1, 0] if "钱" in t or "退" in t else [0, 1]}
                            for i, t in enumerate(body["input"])]
                    self.wfile.write(json.dumps({"data": rows}).encode())
                elif body["stream"]:
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok [1]"}}]}\n\ndata: [DONE]\n\n')
                else:
                    self.wfile.write(b'{"choices":[{"message":{"content":"ok [1]"}}]}')

            def log_message(self, *args):
                pass

        self.assertEqual(json.loads(call("POST", "/ask", {"question": "退款"})[1])["answer"],
                         "[1] 工作日退款会在 3 天内到账。")
        server = HTTPServer(("127.0.0.1", 0), Model)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}/v1"
        with mock.patch.dict(os.environ, {"KNOWLEDGE_API_BASE": base, "KNOWLEDGE_CHAT_MODEL": "m"}):
            self.assertEqual(json.loads(call("POST", "/ask", {"question": "退款"})[1])["answer"], "ok [1]")
            body = call("POST", "/ask", {"question": "退款", "stream": True})[1]
            self.assertEqual([line[7:] for line in body.splitlines() if line.startswith("event: ")],
                             ["sources", "text", "done"])
            os.environ["KNOWLEDGE_EMBED_MODEL"] = "e"
            for mode, found in (("fast", 0), ("hybrid", 1)):
                hits = json.loads(call("POST", "/search", {"question": "钱何时回来", "mode": mode})[1])["hits"]
                self.assertEqual(len(hits), found)
            os.environ["KNOWLEDGE_CHAT_MODEL"] = "broken"
            with mock.patch.object(api.traceback, "print_exc"):
                self.assertEqual(call("POST", "/ask", {"question": "退款"})[0], 502)
                self.assertIn("event: error", call("POST", "/ask", {"question": "退款", "stream": True})[1])
