"""Instrumented LLM judges for real-LLM experiments (Claude Code CLI backend).

Differences from ``judges.LLMJudge``:
- lean CLI invocation (no tools / MCP / slash commands / session persistence,
  JSON-only system prompt, neutral cwd) with ``--output-format json`` so that
  real token usage, cost and API latency are recorded per call;
- failures (CLI error, unparseable output, missing candidate ids) are retried
  and NEVER cached (core ``LLMJudge`` now also retries and never caches
  failed / unparseable output; here a reply with more than half of the
  candidate ids missing also counts as a failure);
- per-question accounting (calls, cache hits, wall seconds, tokens, prompt
  chars) so the cost of a system can be reported even when it is served from
  a shared cache;
- pluggable prompt: ``NECESSITY_PROMPT`` (evidence-conditioned utility) or
  ``RELEVANCE_PROMPT`` (plain relevance, evidence ignored).

Prompt numbering (``legacy_numbering``). The original prompts numbered BOTH the
evidence passages and the candidate passages ``[1], [2], ...`` while asking for
``{"1": p, ...}`` keyed by candidate number. That is ambiguous: the judge
sometimes scores candidate i as if it were evidence passage i (a confident
false positive at a candidate position <= number of evidence passages). The
default now labels evidence ``[E1], [E2], ...`` and keeps candidates ``[1] ..
[n]`` (the JSON keys), and reply keys that look like evidence labels (``"E1"``)
are ignored instead of being mapped to candidate 1. ``legacy_numbering=True``
reproduces the old prompt byte-for-byte (old caches keep replaying). The cache
key of a fixed-numbering prompt that contains evidence is tagged with the
numbering mode, so a legacy cache entry can never be served for it; prompts
without evidence are byte-identical in both modes (no ambiguity) and share keys.

Model in the cache key. Old cache entries are keyed by the SHA-1 of the prompt only, so the same
prompt judged by two models has the same key and the model was separated only by the cache file
path. New entries are keyed in a model namespace (``cache_key(..., model=m)`` = SHA-1 of
``"model=<m>|" + tag + prompt``) and record ``"model": m`` on their cache line. Lookups try the
namespaced key first and fall back to the legacy (model-free) key, so every earlier run still
replays from its cache. The fallback is guarded: when a cache file is loaded, the model recorded
on each line (new entries) or encoded in the file name (``cache_<model>_...jsonl``, the convention
of all legacy caches) must belong to the same model family (haiku / sonnet / opus / exact name) as
the judge's model, otherwise ``CacheModelMismatch`` is raised. A judge whose model is unknown
(backend without a ``.model`` attribute and no ``model=`` argument) keeps the legacy behaviour.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import defaultdict

from .data import Passage

SYSTEM = ("You are a careful, precise relevance-assessment component in a retrieval pipeline. "
          "You output ONLY a single JSON object and nothing else.")

# identical wording to judges.JUDGE_PROMPT (utility / necessity, evidence-conditioned)
NECESSITY_PROMPT = """You are an evidence judge for multi-hop question answering.
Question: {question}

Evidence already collected (may be empty):
{evidence}

Candidate passages:
{candidates}

For EACH candidate, decide whether it is a NECESSARY piece of evidence for answering the question \
— i.e. it supplies a fact on the reasoning chain (possibly an intermediate bridge fact), given the \
evidence already collected. Passages that are merely on-topic but not needed must get a low score.
Return ONLY a JSON object mapping candidate number to a probability in [0,1], e.g. {{"1": 0.9, "2": 0.05}}."""

RELEVANCE_PROMPT = """You are a relevance judge for a search engine.
Question: {question}

Candidate passages:
{candidates}

For EACH candidate, answer: Is this passage relevant to the question?
Return ONLY a JSON object mapping candidate number to a probability in [0,1] that the passage is \
relevant, e.g. {{"1": 0.9, "2": 0.05}}."""


EVIDENCE_PREFIX = "E"  # evidence labels [E1], [E2], ... (fixed numbering)
NUMBERING_TAG = "numbering=evidence-E1|"  # mixed into cache keys of fixed prompts with evidence


def _fmt(ps: list[Passage], maxc: int, prefix: str = "") -> str:
    """``[{prefix}1] title: text`` lines; ``(none)`` if empty. Candidates always use
    ``prefix=""`` (their numbers are the JSON keys); evidence uses ``EVIDENCE_PREFIX``
    unless legacy numbering is requested."""
    return "\n".join(f"[{prefix}{i+1}] {p.title}: {p.text[:maxc]}" for i, p in enumerate(ps)) or "(none)"


# a reply key that names a candidate: "3", "[3]", "C3", "cand 3", "candidate 3"; NOT "E3"/"[E3]"
_CAND_KEY = re.compile(r"^\s*\[?\s*(?:c(?:and(?:idate)?)?)?[\s#.:_-]*(\d+)\s*\]?\s*$", re.I)


def candidate_index(key, strict: bool = True) -> int | None:
    """0-based candidate index named by a reply key, or None. ``strict=False`` is the legacy
    rule (strip every non-digit: ``"E2"`` -> candidate 2)."""
    if not strict:
        digits = re.sub(r"\D", "", str(key))
        return int(digits) - 1 if digits else None
    m = _CAND_KEY.match(str(key))
    return int(m.group(1)) - 1 if m else None


def build_prompt(template: str, question: str, evidence: list[Passage], batch: list[Passage],
                 max_chars: int = 600, legacy_numbering: bool = False) -> str:
    """Fills a judge prompt template. Evidence is numbered ``[E1]..`` (or ``[1]..`` if legacy)."""
    if "{evidence}" in template:
        ev = _fmt(evidence, max_chars, "" if legacy_numbering else EVIDENCE_PREFIX)
        return template.format(question=question, evidence=ev, candidates=_fmt(batch, max_chars))
    return template.format(question=question, candidates=_fmt(batch, max_chars))


def cache_key(prompt: str, legacy_numbering: bool, has_evidence: bool, model: str | None = None) -> str:
    """SHA-1 of the prompt; prompts with evidence under fixed numbering are additionally tagged
    with the numbering mode (they can then never collide with a legacy entry). With ``model``
    the key is namespaced by the model (new entries); ``model=None`` gives the legacy key."""
    tag = "" if (legacy_numbering or not has_evidence) else NUMBERING_TAG
    ns = f"model={model}|" if model else ""
    return hashlib.sha1((ns + tag + prompt).encode()).hexdigest()


MODEL_FAMILIES = ("haiku", "sonnet", "opus")


class CacheModelMismatch(ValueError):
    """A cache file (or entry) recorded for one model was loaded by a judge of another model."""


def model_family(model: str | None) -> str | None:
    """``"haiku"`` for ``haiku`` / ``claude-haiku-5-5`` etc.; other names are returned lower-cased."""
    if not model:
        return None
    m = model.lower()
    return next((f for f in MODEL_FAMILIES if f in m), m)


def cache_file_model(path: str) -> str | None:
    """Model family encoded in a cache file name (``cache_haiku_necessity.jsonl`` -> haiku)."""
    toks = re.split(r"[_.\-]", os.path.basename(path).lower())
    return next((f for f in MODEL_FAMILIES if f in toks), None)


def check_cache_model(recorded: str | None, model: str | None, where: str = "") -> None:
    """Raise ``CacheModelMismatch`` if both models are known and belong to different families."""
    a, b = model_family(recorded), model_family(model)
    if a and b and a != b:
        raise CacheModelMismatch(f"cache {where!r} holds {recorded!r} judgements, judge model is {model!r}")


def load_cache_file(path: str, cache: dict, model: str | None) -> None:
    """Loads ``{"k", "v"[, "model"]}`` lines into ``cache`` after the model check above. Lines
    without ``"k"``/``"v"`` (e.g. call-ledger records sharing the file) are skipped."""
    fm = cache_file_model(path)
    check_cache_model(fm, model, path)
    for line in open(path):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict) or "k" not in d or "v" not in d:
            continue  # not a cache entry (e.g. a call-ledger line in a shard file)
        if d.get("model"):
            check_cache_model(d["model"], model, path)
        cache[d["k"]] = d["v"]


def cache_lookup(cache: dict, prompt: str, legacy_numbering: bool, has_evidence: bool,
                 model: str | None):
    """Model-namespaced key first, then the legacy (model-free) key."""
    if model:
        hit = cache.get(cache_key(prompt, legacy_numbering, has_evidence, model))
        if hit is not None:
            return hit
    return cache.get(cache_key(prompt, legacy_numbering, has_evidence))


_CWD = tempfile.mkdtemp(prefix="iterlex_cli_")


def cli_json_backend(model: str = "haiku", timeout: int = 180, system: str = SYSTEM):
    """Returns call(prompt) -> dict(text, in_tok, out_tok, cost, api_ms, wall_s)."""

    def call(prompt: str) -> dict:
        t0 = time.time()
        r = subprocess.run(["claude", "-p", "--model", model, "--output-format", "json", "--tools", "",
                            "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands",
                            "--system-prompt", system],
                           input=prompt, capture_output=True, text=True, timeout=timeout, cwd=_CWD)
        wall = time.time() - t0
        if r.returncode != 0:
            raise RuntimeError(f"rc={r.returncode} {r.stderr[-300:]} {r.stdout[-300:]}")
        d = json.loads(r.stdout)
        if d.get("is_error"):
            raise RuntimeError(f"is_error: {str(d.get('result'))[:300]}")
        u = d.get("usage", {})
        return {"text": d.get("result", ""),
                "in_tok": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                + u.get("cache_read_input_tokens", 0),
                "out_tok": u.get("output_tokens", 0), "cost": d.get("total_cost_usd", 0.0),
                "api_ms": d.get("duration_api_ms", 0), "wall_s": wall}

    call.model = model  # read by TrackedLLMJudge for the model-namespaced cache key
    return call


def parse_scores(text: str, n: int, strict_keys: bool = False) -> tuple[list[float], int]:
    """Returns (scores, n_missing). Takes the LAST {...} object containing candidate keys.
    ``strict_keys`` (fixed numbering): keys must name a candidate (``"3"``, ``"[3]"``, ``"C3"``);
    evidence-style keys such as ``"E1"`` are ignored. Default False = legacy rule."""
    objs = re.findall(r"\{[^{}]*\}", text, re.S)
    for o in reversed(objs):
        try:
            d = json.loads(o)
        except json.JSONDecodeError:
            continue
        scores: list[float | None] = [None] * n
        for k, v in d.items():
            try:
                i = candidate_index(k, strict=strict_keys)
                if i is not None and 0 <= i < n:
                    scores[i] = min(1.0, max(0.0, float(v)))
            except (ValueError, TypeError):
                continue
        miss = sum(s is None for s in scores)
        if miss < n:
            return [s if s is not None else 0.0 for s in scores], miss
    return [0.0] * n, n


class TrackedLLMJudge:
    def __init__(self, backend, prompt: str = NECESSITY_PROMPT, use_evidence: bool = True,
                 batch_size: int = 10, max_chars: int = 600, cache_path: str | None = None,
                 name: str = "llm", retries: int = 2, call_log: str | None = None,
                 legacy_numbering: bool = False, read_caches: list[str] | None = None,
                 model: str | None = None):
        """``legacy_numbering``: number evidence ``[1]..`` like the candidates (the original,
        ambiguous prompt; use only to replay old results). ``read_caches``: extra cache files
        loaded read-only (e.g. to share no-evidence round-0 judgements with an older run while
        writing new entries to ``cache_path``). ``model``: judge model for the cache key and the
        cache-file check (default: ``backend.model`` if the backend has one; see module docstring)."""
        self.model = model if model is not None else getattr(backend, "model", None)
        self.backend, self.prompt, self.use_evidence = backend, prompt, use_evidence
        self.legacy_numbering = legacy_numbering
        self.batch_size, self.max_chars, self.name, self.retries = batch_size, max_chars, name, retries
        self.cache_path, self.call_log = cache_path, call_log
        self.cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.new_calls = 0          # successful CLI calls made by this object
        self.attempts = 0           # all CLI invocations incl. failures/retries
        self.failures = 0           # batches that failed after all retries (scored 0, not cached)
        self.partial = 0            # batches accepted with some missing ids
        self.per_q: dict[str, list[dict]] = defaultdict(list)
        for path in [*(read_caches or []), *([cache_path] if cache_path else [])]:
            if os.path.exists(path):
                load_cache_file(path, self.cache, self.model)

    def has_evidence(self, evidence) -> bool:
        return bool(evidence) and self.use_evidence and "{evidence}" in self.prompt

    def lookup(self, prompt: str, has_evidence: bool):
        """Cached record for ``prompt`` (namespaced key, then legacy key) or None."""
        with self._lock:
            return cache_lookup(self.cache, prompt, self.legacy_numbering, has_evidence, self.model)

    def _log(self, rec):
        if self.call_log:
            with self._lock, open(self.call_log, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def __call__(self, question, evidence, candidates, query=None):
        qid = query.qid if query else ""
        ev = evidence if self.use_evidence else []
        has_ev = self.has_evidence(evidence)
        out: list[float] = []
        for s in range(0, len(candidates), self.batch_size):
            batch = candidates[s:s + self.batch_size]
            prompt = build_prompt(self.prompt, question, ev, batch, self.max_chars, self.legacy_numbering)
            out += self.judge_prompt(prompt, len(batch), has_ev, qid)
        return out

    def judge_prompt(self, prompt: str, n: int, has_evidence: bool, qid: str = "") -> list[float]:
        """Scores ONE pre-built batch prompt with ``n`` candidates (cache, retries, accounting as
        ``__call__``). Lets a runner replay a precomputed job list without the corpus; the prompt
        must have been built with ``build_prompt`` under this judge's numbering mode."""
        k = cache_key(prompt, self.legacy_numbering, has_evidence, self.model)  # key of a NEW entry
        hit = self.lookup(prompt, has_evidence)
        if hit is not None:
            self.per_q[qid].append({**hit["meta"], "cached": True, "chars": len(prompt)})
            return list(hit["scores"])
        scores, meta, ok, last_err, res = None, None, False, "", None
        for _ in range(self.retries + 1):
            with self._lock:
                self.attempts += 1
            try:
                res = self.backend(prompt)
            except Exception as e:  # noqa: BLE001
                last_err = str(e)[:300]
                self._log({"qid": qid, "judge": self.name, "ok": False, "err": last_err})
                continue
            sc, miss = parse_scores(res["text"], n, strict_keys=not self.legacy_numbering)
            meta = {k2: res[k2] for k2 in ("in_tok", "out_tok", "cost", "api_ms", "wall_s")}
            if miss == n or miss > n // 2:
                last_err = "parse:" + res["text"][:200]
                self._log({"qid": qid, "judge": self.name, "ok": False, "err": last_err, **meta})
                continue
            scores, ok = sc, True
            if miss:
                with self._lock:
                    self.partial += 1
            break
        if not ok:
            with self._lock:
                self.failures += 1
            self.per_q[qid].append({"failed": True, "err": last_err, "chars": len(prompt), **(meta or {})})
            return [0.0] * n
        rec = {"scores": scores, "raw": res["text"][:1000], "meta": meta}
        with self._lock:
            self.new_calls += 1
            self.cache[k] = rec
            if self.cache_path:
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps({"k": k, "v": rec, **({"model": self.model} if self.model else {})}) + "\n")
        self._log({"qid": qid, "judge": self.name, "ok": True, **meta})
        self.per_q[qid].append({**meta, "cached": False, "chars": len(prompt)})
        return scores

    def reset_stats(self):
        self.per_q = defaultdict(list)
        self.new_calls = self.attempts = self.failures = self.partial = 0

    def cost_rows(self, qids) -> list[dict]:
        """Standalone per-question cost (cache hits counted with their original cost)."""
        rows = []
        for q in qids:
            cs = self.per_q.get(q, [])
            rows.append({"qid": q, "calls": len(cs), "new_calls": sum(not c.get("cached", True) for c in cs),
                         "failed": sum(bool(c.get("failed")) for c in cs),
                         "wall_s": sum(c.get("wall_s", 0) for c in cs),
                         "in_tok": sum(c.get("in_tok", 0) for c in cs),
                         "out_tok": sum(c.get("out_tok", 0) for c in cs),
                         "cost": sum(c.get("cost", 0) for c in cs),
                         "chars": sum(c.get("chars", 0) for c in cs)})
        return rows
