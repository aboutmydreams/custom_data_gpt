"""Local server: python -m saas.dev [port]. Serves web/ and the API like Vercel does. Reads .env."""
import mimetypes
import os
import sys
from pathlib import Path
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, make_server

ROOT = Path(__file__).resolve().parent.parent


def load_env(path):
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


def static(environ, start_response):
    from saas.web import app
    path = environ["PATH_INFO"]
    for candidate in (path.lstrip("/"), path.strip("/") + ".html", "index.html" if path == "/" else ""):
        file = (ROOT / "web" / candidate).resolve()
        if candidate and file.is_file() and file.is_relative_to(ROOT / "web"):
            start_response("200 OK", [("Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream"),
                                      ("Cache-Control", "no-store")])
            return [file.read_bytes()]
    return app(environ, start_response)


class Server(ThreadingMixIn, WSGIServer):
    daemon_threads = True


if __name__ == "__main__":
    load_env(ROOT / ".env")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    print(f"http://localhost:{port}")
    make_server("127.0.0.1", port, static, server_class=Server).serve_forever()
