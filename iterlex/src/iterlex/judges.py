"""Evidence judges.

A judge scores each candidate passage *conditioned on the question and the
evidence accepted so far*, returning P(candidate is a necessary piece of
evidence). Interface:

    judge(question, evidence: list[Passage], candidates: list[Passage], query=None) -> list[float]

Implementations
- OracleJudge          gold labels (upper bound on judge quality)
- NoisyOracleJudge     oracle with controlled false-positive / false-negative
                       rates and optional score noise (calibration studies)
- LexicalRelevanceJudge  "relevance, not utility": accepts passages lexically
                       similar to the question — a cheap proxy for a reranker
- LLMJudge             any LLM via a pluggable backend (Claude Code CLI,
                       Anthropic SDK, or any OpenAI-compatible endpoint such as
                       vLLM / Ollama), batched, with an on-disk cache
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import threading
from typing import Callable, Protocol

from .data import Passage, Query
from .llm_judges import EVIDENCE_PREFIX, _fmt, cache_key, cache_lookup, candidate_index, load_cache_file
from .tokenize import EnglishTokenizer


class Judge(Protocol):
    def __call__(self, question: str, evidence: list[Passage], candidates: list[Passage],
                 query: Query | None = None) -> list[float]: ...


class OracleJudge:
    name = "oracle"

    def __call__(self, question, evidence, candidates, query=None):
        gold = set(query.gold) if query else set()
        return [1.0 if c.pid in gold else 0.0 for c in candidates]


class NoisyOracleJudge:
    """Oracle with FP rate ``fp`` (accept a non-gold) and FN rate ``fn`` (reject
    a gold). ``sigma`` adds Gaussian noise to scores
    (false positives are drawn independently for each non-gold passage)."""

    def __init__(self, fp: float = 0.0, fn: float = 0.0, sigma: float = 0.0, seed: int = 0):
        self.fp, self.fn, self.sigma = fp, fn, sigma
        self.seed = seed
        self.name = f"noisy(fp={fp},fn={fn},sigma={sigma})"

    def __call__(self, question, evidence, candidates, query=None):
        gold = set(query.gold) if query else set()
        out = []
        for c in candidates:
            # deterministic per (seed, query, passage) so that reruns are stable
            h = int(hashlib.md5(f"{self.seed}|{query.qid if query else ''}|{c.pid}".encode()).hexdigest()[:8], 16)
            rng = random.Random(h)
            if c.pid in gold:
                s = 0.0 if rng.random() < self.fn else 1.0
            else:
                s = 1.0 if rng.random() < self.fp else 0.0
            if self.sigma:
                s = min(1.0, max(0.0, s + rng.gauss(0, self.sigma)))
            out.append(s)
        return out


class LexicalRelevanceJudge:
    """Scores = fraction of question terms covered by the passage (ignores the
    evidence chain). Models a relevance-only judge/reranker."""

    name = "lexrel"

    def __init__(self, tok=None):
        self.tok = tok or EnglishTokenizer()

    def __call__(self, question, evidence, candidates, query=None):
        q = set(self.tok(question))
        if not q:
            return [0.0] * len(candidates)
        return [len(q & set(self.tok(c.content))) / len(q) for c in candidates]


class MixtureJudge:
    """With prob ``alpha`` use judge A's score, else judge B's (per passage)."""

    def __init__(self, a: Judge, b: Judge, alpha: float, seed: int = 0):
        self.a, self.b, self.alpha, self.seed = a, b, alpha, seed
        self.name = f"mix({getattr(a,'name','a')},{getattr(b,'name','b')},{alpha})"

    def __call__(self, question, evidence, candidates, query=None):
        sa = self.a(question, evidence, candidates, query)
        sb = self.b(question, evidence, candidates, query)
        out = []
        for c, x, y in zip(candidates, sa, sb):
            h = int(hashlib.md5(f"{self.seed}|{query.qid if query else ''}|{c.pid}".encode()).hexdigest()[:8], 16)
            r = random.Random(h).random()  # deterministic across processes (hash() is salted)
            out.append(x if r < self.alpha else y)
        return out


# ----------------------------------------------------------------------------
# LLM judge
# ----------------------------------------------------------------------------
JUDGE_PROMPT = """You are an evidence judge for multi-hop question answering.
Question: {question}

Evidence already collected (may be empty):
{evidence}

Candidate passages:
{candidates}

For EACH candidate, decide whether it is a NECESSARY piece of evidence for answering the question \
— i.e. it supplies a fact on the reasoning chain (possibly an intermediate bridge fact), given the \
evidence already collected. Passages that are merely on-topic but not needed must get a low score.
Return ONLY a JSON object mapping candidate number to a probability in [0,1], e.g. {{"1": 0.9, "2": 0.05}}."""


# Evidence is numbered [E1], [E2], ... and candidates [1], [2], ... (the JSON keys); see the
# ``legacy_numbering`` note in llm_judges (``_fmt`` / ``cache_key`` / ``candidate_index`` live there).


def claude_cli_backend(model: str = "haiku", timeout: int = 180) -> Callable[[str], str]:
    """Uses the locally authenticated `claude` CLI (Claude Code) in print mode."""

    def call(prompt: str) -> str:
        r = subprocess.run(["claude", "-p", "--model", model, "--output-format", "text"],
                           input=prompt, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-500:])
        return r.stdout

    call.model = model  # model-namespaced cache keys (llm_judges module docstring)
    return call


def anthropic_backend(model: str = "claude-haiku-5-5", max_tokens: int = 512) -> Callable[[str], str]:
    """Uses the Anthropic SDK (needs ANTHROPIC_API_KEY)."""
    import anthropic

    client = anthropic.Anthropic()

    def call(prompt: str) -> str:
        m = client.messages.create(model=model, max_tokens=max_tokens,
                                   messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in m.content if getattr(b, "type", "") == "text")

    call.model = model
    return call


def openai_compatible_backend(base_url: str = "http://localhost:8000/v1", model: str = "default",
                              api_key_env: str | None = "OPENAI_API_KEY", max_tokens: int = 512,
                              temperature: float = 0.0, timeout: int = 180,
                              extra_body: dict | None = None) -> Callable[[str], str]:
    """Any OpenAI-compatible ``/chat/completions`` endpoint (vLLM, Ollama,
    llama.cpp server, LM Studio, SGLang, TGI, OpenAI itself, ...), stdlib only.

    ``base_url`` should end with ``/v1`` (e.g. Ollama: ``http://localhost:11434/v1``).
    The API key is read from the environment variable ``api_key_env`` at call
    time; if it is unset the request is sent without an Authorization header
    (fine for local servers). ``<think>...</think>`` blocks emitted by reasoning
    models (Qwen3, DeepSeek-R1) are stripped before the text is returned.
    """
    import urllib.error
    import urllib.request

    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"

    def call(prompt: str) -> str:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": temperature, **(extra_body or {})}
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(api_key_env) if api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} from {url}: {e.read()[:500]!r}") from e
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        text = msg.get("content") or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S)

    call.model = model
    return call


class LLMJudge:
    def __init__(self, backend: Callable[[str], str], batch_size: int = 10, max_chars: int = 600,
                 cache_path: str | None = None, name: str = "llm", retries: int = 2,
                 legacy_numbering: bool = False, model: str | None = None):
        """``model``: judge model, mixed into the cache key of new entries and checked against the
        model recorded in the cache file (default ``backend.model``; see llm_judges docstring).
        ``legacy_numbering=True`` numbers the evidence ``[1]..`` like the candidates (the
        original, ambiguous prompt: the judge can confuse candidate i with evidence passage i);
        keep it only to replay old caches. Default: evidence ``[E1]..``, candidates ``[1]..``."""
        self.backend, self.batch_size, self.max_chars = backend, batch_size, max_chars
        self.model = model if model is not None else getattr(backend, "model", None)
        self.name, self.retries = name, retries
        self.legacy_numbering = legacy_numbering
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        self.calls = 0
        self.last_error: str | None = None
        self._lock = threading.Lock()
        if cache_path and os.path.exists(cache_path):
            load_cache_file(cache_path, self.cache, self.model)

    @staticmethod
    def parse(text: str, n: int, strict_keys: bool = False) -> list[float]:
        """Scores from the reply's JSON object. ``strict_keys`` (fixed numbering): only keys that
        name a candidate (``"3"``, ``"[3]"``, ``"cand 3"``, ``"C3"``) count; ``"E1"`` is ignored."""
        m = re.search(r"\{.*\}", text, re.S)
        scores = [0.0] * n
        if not m:
            return scores
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return scores
        for k, v in d.items():
            try:
                i = candidate_index(k, strict=strict_keys)
                if i is not None and 0 <= i < n:
                    scores[i] = float(v)
            except (ValueError, TypeError):
                continue
        return scores

    @staticmethod
    def parse_ok(text: str) -> bool:
        """True iff ``text`` contains a decodable JSON object (what ``parse``
        reads scores from). Empty output, no ``{...}`` or broken JSON is a
        parse failure: ``__call__`` retries it and never caches it. A valid
        object without candidate ids (e.g. ``{}``) is a (zero-score) answer."""
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            return False
        try:
            return isinstance(json.loads(m.group(0)), dict)
        except json.JSONDecodeError:
            return False

    def __call__(self, question, evidence, candidates, query=None):
        """Scores per candidate. Backend exceptions and unparseable output (see
        ``parse_ok``) are retried up to ``retries`` times; if every attempt
        fails the batch scores 0.0, the failure is recorded in ``last_error``
        and nothing is cached, so a later call asks the backend again."""
        out: list[float] = []
        for s in range(0, len(candidates), self.batch_size):
            batch = candidates[s:s + self.batch_size]
            ev = _fmt(evidence, self.max_chars, "" if self.legacy_numbering else EVIDENCE_PREFIX)
            prompt = JUDGE_PROMPT.format(question=question, evidence=ev, candidates=_fmt(batch, self.max_chars))
            k = cache_key(prompt, self.legacy_numbering, bool(evidence), self.model)  # key of a NEW entry
            hit = cache_lookup(self.cache, prompt, self.legacy_numbering, bool(evidence), self.model)
            if hit is not None:
                out += hit["scores"]
                continue
            text, err, ok = "", None, False
            for _ in range(self.retries + 1):
                try:
                    text = self.backend(prompt)
                except Exception as e:  # noqa: BLE001
                    text, err = "", e
                    continue
                if self.parse_ok(text):
                    ok = True
                    break
                err = f"unparseable judge output: {(text or '')[:200]!r}"
            scores = self.parse(text, len(batch), strict_keys=not self.legacy_numbering) if ok else [0.0] * len(batch)
            with self._lock:
                self.calls += 1
                if not ok:  # failed / unparseable on every attempt: score 0 but do NOT cache it
                    self.last_error = str(err)
                    out += scores
                    continue
                self.cache[k] = {"scores": scores, "raw": text[:2000], "err": None}
                if self.cache_path:
                    with open(self.cache_path, "a") as f:
                        f.write(json.dumps({"k": k, "v": self.cache[k], **({"model": self.model} if self.model else {})}) + "\n")
            out += scores
        return out
