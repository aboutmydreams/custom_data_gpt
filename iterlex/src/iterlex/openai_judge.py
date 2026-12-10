"""OpenAI-compatible chat-completions judge backend with a multi-key pool (e.g. Zhipu GLM).

``openai_compat_json_backend`` returns the same ``call(prompt) -> dict(text, in_tok, out_tok, cost,
api_ms, wall_s, ...)`` contract as ``llm_judges.cli_json_backend``, so it plugs into
``TrackedLLMJudge`` unchanged: same prompts (``NECESSITY_PROMPT`` / ``RELEVANCE_PROMPT``, evidence
``[E1]..``), same system prompt (``llm_judges.SYSTEM``), same parsing, same model-namespaced cache
keys (``sha1("model=<m>|" + tag + prompt)``) and ``CacheModelMismatch`` guard.
``OpenAICompatJudge`` is the ready-made ``TrackedLLMJudge`` on top of it.

Transport (stdlib ``urllib`` only):
- API keys from the environment: ``ZHIPU_API_KEYS`` (comma / whitespace separated) or
  ``ZHIPU_API_KEY``, or passed explicitly. Keys are never logged, never put in exceptions (any key
  text echoed by a server is redacted to ``key<i>``) and never stored in ``repr``.
- ``KeyPool``: at most ONE in-flight request per key (callers block until a key is free), so N
  worker threads over K keys give concurrency min(N, K) with each key strictly serial.
- Retries with exponential backoff + full jitter on HTTP 429, 5xx, 408, timeouts / connection
  errors, malformed responses, and rate-limit error bodies (Zhipu ``1302`` concurrency, ``1303``
  frequency, ``1305`` overloaded). A rate-limited key is put on cooldown and the retry takes the
  next free key (rotation); ``Retry-After`` is honoured. Keys that are invalid or out of quota
  (HTTP 401/403, Zhipu ``1000``-``1004``, ``1113``, ``1304``) are retired from the pool. Other 4xx
  (and the ``1301`` content filter) are not retried here.
- Reasoning: ``thinking="disabled"`` sends ``{"thinking": {"type": "disabled"}}`` (Zhipu GLM-4.5+);
  only the final ``message.content`` is parsed (``reasoning_content`` and ``<think>..</think>``
  blocks are dropped; reasoning tokens are still counted from ``usage``).
- ``ledger``: optional callable receiving one dict per HTTP attempt (timestamp, key label, status,
  error code, latency, tokens) -- never the key itself.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

from .llm_judges import NECESSITY_PROMPT, SYSTEM, TrackedLLMJudge

ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
ZHIPU_MODEL = "glm-4.7-flash"
KEY_ENV = ("ZHIPU_API_KEYS", "ZHIPU_API_KEY")

RATE_LIMIT_CODES = frozenset({"1302", "1303", "1305"})
KEY_DEAD_CODES = frozenset({"1000", "1001", "1002", "1003", "1004", "1113", "1304"})


class JudgeAPIError(RuntimeError):
    """An API failure. ``retryable``: worth another attempt; ``rate_limited``: put the key on
    cooldown; ``key_dead``: retire the key. The message never contains a key."""

    def __init__(self, msg: str, status: int | None = None, code: str | None = None,
                 retryable: bool = False, rate_limited: bool = False, key_dead: bool = False,
                 retry_after: float | None = None):
        super().__init__(msg)
        self.status, self.code = status, code
        self.retryable, self.rate_limited, self.key_dead = retryable, rate_limited, key_dead
        self.retry_after = retry_after


def keys_from_env(names=KEY_ENV, environ=None) -> list[str]:
    """Keys from the first non-empty variable of ``names`` (comma / whitespace separated, deduped)."""
    env = os.environ if environ is None else environ
    for n in names:
        raw = env.get(n, "")
        keys = [k for k in re.split(r"[,\s]+", raw) if k]
        if keys:
            return list(dict.fromkeys(keys))
    return []


class KeyPool:
    """Leases API keys so that each key has at most one request in flight.

    ``acquire()`` blocks until a live key is free and off cooldown and returns its index (least
    recently released first); ``release(i, cooldown=s)`` returns it, unavailable for ``s`` seconds;
    ``release(i, dead=True)`` retires it. Only labels (``key1`` ..) ever leave this object."""

    def __init__(self, keys: list[str]):
        keys = [k for k in keys if k]
        if not keys:
            raise ValueError(f"no API key: set {KEY_ENV[0]} (comma separated) or {KEY_ENV[1]}")
        self._keys = list(keys)
        self._free = list(range(len(keys)))
        self._cool = [0.0] * len(keys)
        self._dead: set[int] = set()
        self._cv = threading.Condition()
        self.stats = [{"calls": 0, "rate_limited": 0, "errors": 0} for _ in keys]

    def __len__(self) -> int:
        return len(self._keys) - len(self._dead)

    def __repr__(self) -> str:
        return f"KeyPool(n_keys={len(self._keys)}, live={len(self)})"

    @staticmethod
    def label(i: int) -> str:
        return f"key{i + 1}"

    def key(self, i: int) -> str:
        return self._keys[i]

    def redact(self, text: str) -> str:
        """Replaces every key (and any ``Bearer <token>``) in ``text`` by its label."""
        for i, k in enumerate(self._keys):
            if k in text:
                text = text.replace(k, self.label(i))
        return re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}", "Bearer <redacted>", text)

    def acquire(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while True:
                if len(self) == 0:
                    raise JudgeAPIError("all API keys are invalid or out of quota", key_dead=True)
                now = time.monotonic()
                ready = [i for i in self._free if self._cool[i] <= now]
                if ready:
                    self._free.remove(ready[0])
                    return ready[0]
                waits = [self._cool[i] - now for i in self._free]
                wait = min(waits) if waits else None  # None: all busy -> wait for a release
                if deadline is not None:
                    left = deadline - now
                    if left <= 0:
                        raise TimeoutError("no API key became free")
                    wait = left if wait is None else min(wait, left)
                self._cv.wait(wait)

    def release(self, i: int, cooldown: float = 0.0, dead: bool = False) -> None:
        with self._cv:
            if dead:
                self._dead.add(i)
            else:
                self._cool[i] = time.monotonic() + max(0.0, cooldown)
                self._free.append(i)
            self._cv.notify_all()


def _urlopen(url: str, data: bytes, headers: dict, timeout: float):
    """POST; returns (status, headers, body bytes). HTTP errors are returned, not raised."""
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except Exception:  # noqa: BLE001
            body = b""
        return e.code, dict(e.headers or {}), body


NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError,
                  http.client.HTTPException, OSError)


def _retry_after(headers: dict) -> float | None:
    for k, v in (headers or {}).items():
        if k.lower() == "retry-after":
            try:
                return max(0.0, float(v))
            except (TypeError, ValueError):
                return None
    return None


def classify_response(status: int, headers: dict, body: bytes):
    """Returns (data, None) for a usable reply, else (data_or_None, JudgeAPIError)."""
    try:
        d = json.loads(body.decode("utf-8", "replace")) if body else None
    except json.JSONDecodeError:
        d = None
    err = d.get("error") if isinstance(d, dict) else None
    code = msg = None
    if isinstance(err, dict):
        code = str(err.get("code")) if err.get("code") is not None else None
        msg = str(err.get("message") or "")[:200]
    elif err:
        msg = str(err)[:200]
    ra = _retry_after(headers)
    text = f"HTTP {status}" + (f" code={code}" if code else "") + (f": {msg}" if msg else "")
    if code in KEY_DEAD_CODES:
        return d, JudgeAPIError(text, status, code, retryable=True, key_dead=True)
    if code in RATE_LIMIT_CODES or status == 429:
        return d, JudgeAPIError(text, status, code, retryable=True, rate_limited=True, retry_after=ra)
    if status in (401, 403):
        return d, JudgeAPIError(text, status, code, retryable=True, key_dead=True)
    if status >= 500 or status == 408:
        return d, JudgeAPIError(text, status, code, retryable=True, retry_after=ra)
    if status >= 400 or err is not None:
        return d, JudgeAPIError(text, status, code)
    if not isinstance(d, dict) or not d.get("choices"):
        return d, JudgeAPIError(f"HTTP {status}: malformed reply (no choices)", status, retryable=True)
    return d, None


def final_text(message: dict) -> str:
    """Final answer of a chat message: ``content`` (str or list of text parts) without any
    ``<think>..</think>`` block; ``reasoning_content`` is ignored."""
    c = message.get("content") or ""
    if isinstance(c, list):
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    c = re.sub(r"<think>.*?</think>", "", str(c), flags=re.S)
    if "</think>" in c:  # opening tag eaten by the server
        c = c.rsplit("</think>", 1)[1]
    return c.strip()


def openai_compat_json_backend(url: str = ZHIPU_URL, model: str = ZHIPU_MODEL,
                               keys: list[str] | KeyPool | None = None, temperature: float = 0.0,
                               max_tokens: int = 1024, timeout: float = 120.0, system: str = SYSTEM,
                               thinking: str | None = "disabled", extra_body: dict | None = None,
                               max_attempts: int = 8, backoff_base: float = 2.0, backoff_cap: float = 60.0,
                               ledger: Callable[[dict], None] | None = None, opener=None,
                               sleep: Callable[[float], None] = time.sleep, rng: random.Random | None = None):
    """``call(prompt) -> dict(text, in_tok, out_tok, reasoning_tok, cost, api_ms, wall_s, key,
    attempts, finish_reason)`` for an OpenAI-compatible ``/chat/completions`` endpoint.

    ``keys``: list, ``KeyPool`` or None (= ``keys_from_env()``). ``thinking``: ``"disabled"`` /
    ``"enabled"`` sends Zhipu's ``thinking`` field, None sends nothing. ``extra_body`` is merged
    into the request. ``opener(url, data, headers, timeout) -> (status, headers, body)`` replaces
    the HTTP layer (tests). ``cost`` is always 0.0 (no price table); tokens come from ``usage``.
    """
    pool = keys if isinstance(keys, KeyPool) else KeyPool(keys if keys is not None else keys_from_env())
    opener = opener or _urlopen
    rng = rng or random.Random()
    body_base = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "stream": False}
    if thinking:
        body_base["thinking"] = {"type": thinking}
    body_base.update(extra_body or {})

    def backoff(attempt: int, hint: float | None) -> float:
        d = rng.uniform(0, min(backoff_cap, backoff_base * 2 ** attempt))  # full jitter
        return max(d, hint or 0.0)

    def call(prompt: str) -> dict:
        body = {**body_base, "messages": [{"role": "system", "content": system},
                                          {"role": "user", "content": prompt}]}
        data = json.dumps(body).encode()
        t_call = time.time()
        last: JudgeAPIError | None = None
        for attempt in range(max_attempts):
            i = pool.acquire()
            cooldown, dead, delay, out, err = 0.0, False, 0.0, None, None
            t0 = time.time()
            try:
                try:
                    status, hdrs, raw = opener(url, data, {"Content-Type": "application/json",
                                                           "Authorization": f"Bearer {pool.key(i)}"}, timeout)
                except NETWORK_ERRORS as e:
                    status, err = None, JudgeAPIError(f"network: {type(e).__name__}: {str(e)[:150]}",
                                                      retryable=True)
                else:
                    d, err = classify_response(status, hdrs, raw)
                    if err is None:
                        ch = d["choices"][0] or {}
                        u = d.get("usage") or {}
                        det = u.get("completion_tokens_details") or {}
                        lat = time.time() - t0
                        out = {"text": final_text(ch.get("message") or {}),
                               "in_tok": int(u.get("prompt_tokens") or 0),
                               "out_tok": int(u.get("completion_tokens") or 0),
                               "reasoning_tok": int(det.get("reasoning_tokens") or 0),
                               "cost": 0.0, "api_ms": int(lat * 1000), "wall_s": time.time() - t_call,
                               "key": pool.label(i), "attempts": attempt + 1,
                               "finish_reason": ch.get("finish_reason")}
                if err is not None:
                    err = JudgeAPIError(pool.redact(str(err)), err.status, err.code, err.retryable,
                                        err.rate_limited, err.key_dead, err.retry_after)
                    pool.stats[i]["errors"] += 1
                    if err.key_dead:
                        dead = True
                    elif err.rate_limited:
                        pool.stats[i]["rate_limited"] += 1
                        cooldown = delay = backoff(attempt, err.retry_after)
                    elif err.retryable:
                        delay = backoff(attempt, err.retry_after)
                else:
                    pool.stats[i]["calls"] += 1
            finally:
                pool.release(i, cooldown=cooldown, dead=dead)
            if ledger is not None:
                rec = {"t": t0, "latency_s": round(time.time() - t0, 3), "key": pool.label(i),
                       "attempt": attempt + 1, "status": status, "ok": err is None, "model": model}
                if out is not None:
                    rec.update({k: out[k] for k in ("in_tok", "out_tok", "reasoning_tok", "finish_reason")})
                else:
                    rec.update({"code": err.code, "err": str(err)[:200], "rate_limited": err.rate_limited,
                                "key_dead": err.key_dead})
                ledger(rec)
            if out is not None:
                return out
            last = err
            if not err.retryable:
                raise err
            if delay and not err.rate_limited:
                sleep(delay)  # 5xx / network: wait (rate limits wait via the key's cooldown)
        raise JudgeAPIError(f"gave up after {max_attempts} attempts: {last}", last.status if last else None,
                            last.code if last else None)

    call.model = model  # TrackedLLMJudge: model-namespaced cache keys + cache-file model check
    call.pool = pool
    call.config = {"url": url, "model": model, "temperature": temperature, "max_tokens": max_tokens,
                   "thinking": thinking, "extra_body": extra_body or {}, "system_prompt": "llm_judges.SYSTEM"
                   if system == SYSTEM else "custom"}
    return call


class OpenAICompatJudge(TrackedLLMJudge):
    """``TrackedLLMJudge`` over ``openai_compat_json_backend`` (default: Zhipu ``glm-4.7-flash``).

    ``judge_kw`` go to ``TrackedLLMJudge`` (``batch_size``, ``max_chars``, ``cache_path``, ``retries``,
    ``legacy_numbering``, ``read_caches``, ``call_log``, ``name``); backend options as in
    ``openai_compat_json_backend``. The cache namespace is ``model`` (``cache_model`` overrides it)."""

    def __init__(self, prompt: str = NECESSITY_PROMPT, use_evidence: bool = True, *, url: str = ZHIPU_URL,
                 model: str = ZHIPU_MODEL, keys=None, temperature: float = 0.0, max_tokens: int = 1024,
                 timeout: float = 120.0, thinking: str | None = "disabled", extra_body: dict | None = None,
                 max_attempts: int = 8, ledger=None, opener=None, cache_model: str | None = None,
                 backend_kw: dict | None = None, **judge_kw):
        be = openai_compat_json_backend(url, model, keys, temperature, max_tokens, timeout, thinking=thinking,
                                        extra_body=extra_body, max_attempts=max_attempts, ledger=ledger,
                                        opener=opener, **(backend_kw or {}))
        judge_kw.setdefault("name", model)
        super().__init__(be, prompt, use_evidence, model=cache_model or model, **judge_kw)
        self.pool = be.pool
