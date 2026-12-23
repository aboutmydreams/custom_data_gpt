"""Wire-level tests; the provider is loopback-only, deterministic and has no key."""
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from knowledge_base import KnowledgeBase
from knowledge_provider import OpenAIKnowledgeProvider


class ProviderTest(unittest.TestCase):
    def test_public_api_with_local_json_and_sse_server(self):
        requests = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                requests.append((self.path, body))
                if self.path == "/v1/embeddings":
                    data = [{"index": i, "embedding": [1, 0] if "A" in s else [0, 1]}
                            for i, s in enumerate(body["input"])]
                    payload = json.dumps({"data": data[::-1]}).encode()
                elif not body["stream"]:
                    payload = b'{"choices":[{"message":{"content":"Answer [1]"}}]}'
                else:
                    payload = (b':heartbeat\n\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                               b'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
                               b'data: {"choices":[{"delta":{"content":" [1]"}}]}\n\ndata: [DONE]\n\n')
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = HTTPServer(("127.0.0.1", 0), Endpoint)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            provider = OpenAIKnowledgeProvider(api_base=f"http://127.0.0.1:{server.server_port}/v1",
                                               chat_model="test-chat", embedding_model="fixture")
            with tempfile.TemporaryDirectory() as tmp:
                with KnowledgeBase(Path(tmp)/"knowledge.db", embed=provider.embed, embedding_id="fixture") as kb:
                    kb.upsert("alpha", "A manual")
                    kb.upsert("private-other", "unrelated")
                    self.assertEqual(kb.ask("A", generate=provider.complete).text, "Answer [1]")
                    trace = list(kb.stream("A", provider.stream, mode="fast"))
                    self.assertEqual([v for k, v in trace if k == "text"], ["A", " [1]"])
                    self.assertEqual(trace[0][1][0].source, "alpha")
                    self.assertEqual(sum(p.endswith("embeddings") for p, b in requests), 3)
                    prompts = [b["messages"][1]["content"] for p, b in requests if p.endswith("completions")]
                    self.assertTrue(all("A manual" in p and "unrelated" not in p for p in prompts))
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_untrusted_transport_rejected(self):
        for url in ["http://remote.invalid/v1", "https://u:p@example.invalid/v1", "file:///tmp"]:
            with self.assertRaises(ValueError):
                OpenAIKnowledgeProvider(api_base=url)
