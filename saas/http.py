"""Outbound JSON over HTTPS, standard library only."""
import json
from urllib import error, request
from urllib.parse import urlsplit


class UpstreamError(Exception):
    """Carries no secrets: only the host, the status and a short response excerpt for the log."""


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


_opener = request.build_opener(_NoRedirect())


def call(url, *, method=None, headers=None, body=None, form=None, timeout=15):
    data, sent = None, {"Accept": "application/json", "User-Agent": "custom-data-gpt/1.0", **(headers or {})}
    if body is not None:
        data = json.dumps(body).encode()
        sent["Content-Type"] = "application/json"
    elif form is not None:
        data = form.encode()
        sent["Content-Type"] = "application/x-www-form-urlencoded"
    host = urlsplit(url).hostname
    try:
        with _opener.open(request.Request(url, data, sent, method=method), timeout=timeout) as response:
            return json.loads(response.read() or b"{}")
    except error.HTTPError as exc:
        raise UpstreamError(f"{host} returned {exc.code}: {exc.read(300)!r}") from None
    except (OSError, ValueError) as exc:
        raise UpstreamError(f"{host} failed: {type(exc).__name__}") from None
