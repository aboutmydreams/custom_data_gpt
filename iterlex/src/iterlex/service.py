"""Application layer: index persistence, judge/selector factories, a
``Pipeline`` convenience class, a corpus audit, and a stdlib HTTP JSON API.

Typical use::

    from iterlex.service import Pipeline
    pipe = Pipeline.from_jsonl("corpus.jsonl", lang="en", judge="lexrel", selector="tfidf")
    res = pipe.search("Who directed the film that won ... ?")
    for e in res["evidence"]:
        print(e["round"], e["title"], e["score"])

Everything here is built on the public core API (``LexicalIndex``,
``IterativeRetriever``, judges, selectors) and adds no dependencies.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
from collections import Counter
from dataclasses import fields
from typing import Any, Callable

from .data import TEXT_KEYS as _DATA_TEXT_KEYS
from .data import Passage, Query
from .engine import EngineConfig, IterativeRetriever, Trace, bm25_trace
from .expand import SELECTORS, TfidfSelector, UnionSelector
from .expand_plus import PLUS_SELECTORS
from .index import LexicalIndex
from .judges import (LexicalRelevanceJudge, LLMJudge, NoisyOracleJudge, OracleJudge, anthropic_backend,
                     claude_cli_backend, openai_compatible_backend)
from .sag2_like import Sag2Config, Sag2Retriever
from .tokenize import ChineseTokenizer, EnglishTokenizer, get_tokenizer  # noqa: F401  (kept importable from here)

INDEX_FORMAT = 1
JUDGES = ("none", "oracle", "noisy", "lexrel", "claude", "openai")
#: every selector name accepted by ``make_selector`` (core + ``expand_plus``).
#: ``expand.SELECTORS`` itself is left unchanged.
ALL_SELECTORS = {**SELECTORS, **PLUS_SELECTORS}
ENGINES = ("iter", "sag2")

#: Named configurations. AE@10 numbers: MuSiQue, 500 questions, plain
#: ``OracleJudge`` (``iterlex eval --dataset musique --n 500 --judge oracle
#: --preset NAME``): *oracle-judge upper bounds*, not what a
#: real (LLM / lexical) judge achieves. ``judged`` = passages judged / question.
PRESETS: dict[str, dict] = {
    "fast": {"engine": "iter", "selector": "entband", "m": 16,
             "config": {"max_rounds": 4, "cands_per_round": 20},
             "oracle_musique_ae10": 70.0, "judged": 51},
    "balanced": {"engine": "iter", "selector": "entband", "m": 20,
                 "config": {"max_rounds": 8, "cands_round0": 100, "cands_per_round": 50, "patience": 2},
                 "oracle_musique_ae10": 90.0, "judged": 283},
    "sag2": {"engine": "sag2", "selector": None, "m": None, "config": {}, "sag2": {},
             "oracle_musique_ae10": 80.4, "judged": 327},
}


# ---------------------------------------------------------------------------
# corpus loading
# ---------------------------------------------------------------------------
TEXT_KEYS = _DATA_TEXT_KEYS  # same accepted body-field names as data.load_jsonl


def load_corpus(path: str) -> list[Passage]:
    """Read a corpus JSONL file: one ``{"id", "title", "text", ...}`` object per line.

    ``id`` (any JSON scalar) is optional and is kept as ``meta["doc_id"]`` so
    results can be mapped back to your own documents; ``title`` is optional;
    the body may also be called ``contents``/``content``/``body``. All other
    keys are kept in ``Passage.meta``. Blank lines are skipped.
    """
    out: list[Passage] = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: invalid JSON ({e})") from None
            text = next((d[k] for k in TEXT_KEYS if k in d), None)
            if text is None:
                raise ValueError(f"{path}:{ln}: no text field (expected one of {TEXT_KEYS})")
            i = len(out)
            meta = {k: v for k, v in d.items() if k not in ("id", "title") and k not in TEXT_KEYS}
            meta["doc_id"] = d.get("id", i)
            out.append(Passage(i, d.get("title", "") or "", str(text), meta))
    return out


def doc_id(p: Passage):
    return p.meta.get("doc_id", p.pid)


# ---------------------------------------------------------------------------
# index build / persistence
# ---------------------------------------------------------------------------
def make_tokenizer(lang: str = "en", tokenizer: str = "auto"):
    """``lang`` en|zh; for zh ``tokenizer`` auto (jieba if importable, else
    char uni+bigrams) | jieba (required) | bigram (force the fallback).
    ``tokenizer`` may also be any callable ``str -> list[str]`` (your own
    segmenter / analyser), which is then used for every language."""
    if callable(tokenizer):
        return tokenizer
    if lang == "zh":
        return ChineseTokenizer(mode=tokenizer)
    if lang == "en":
        return EnglishTokenizer()
    raise ValueError(f"unsupported lang {lang!r} (en|zh)")


def tokenizer_kind(tok) -> str:
    if not isinstance(tok, (ChineseTokenizer, EnglishTokenizer)):
        return "custom:" + str(getattr(tok, "name", getattr(tok, "__name__", type(tok).__name__)))
    if isinstance(tok, ChineseTokenizer):
        return "zh-jieba" if tok.jieba is not None else "zh-bigram"
    return "en-snowball" if getattr(tok, "_stemmer", None) is not None else "en-plain"


def build_index(passages: list[Passage], lang: str = "en", tokenizer: Any = "auto",
                k1: float = 1.2, b: float = 0.75) -> LexicalIndex:
    """Like ``LexicalIndex(passages, lang)`` but lets you choose the tokenizer:
    ``"auto"``/``"jieba"``/``"bigram"`` or a callable ``str -> list[str]``.
    Records ``lang``/``k1``/``b`` on the index."""
    if tokenizer == "auto":
        idx = LexicalIndex(passages, lang=lang, k1=k1, b=b)
    else:
        idx = _assemble(passages, make_tokenizer(lang, tokenizer), None, k1, b)
    idx.lang, idx.k1, idx.b = lang, k1, b
    return idx


def _assemble(passages, tok, doc_tokens, k1, b, retriever=None) -> LexicalIndex:
    """Populate a ``LexicalIndex`` without re-running its constructor (same
    attributes, same vocab order as ``LexicalIndex.__init__``)."""
    import bm25s

    idx = LexicalIndex.__new__(LexicalIndex)
    idx.passages = passages
    idx.tok = tok
    idx.doc_tokens = doc_tokens if doc_tokens is not None else [tok(p.content) for p in passages]
    idx.vocab = {}
    ids = [[idx.vocab.setdefault(t, len(idx.vocab)) for t in toks] for toks in idx.doc_tokens]
    idx.df = Counter()
    for toks in idx.doc_tokens:
        idx.df.update(set(toks))
    idx.N = len(passages)
    if retriever is None:
        retriever = bm25s.BM25(k1=k1, b=b)
        retriever.index(bm25s.tokenization.Tokenized(ids=ids, vocab=idx.vocab), show_progress=False)
    idx.retriever = retriever
    return idx


def save_index(index: LexicalIndex, path: str) -> None:
    """Persist an index to directory ``path`` (JSON + gzip + bm25s npy; no pickle,
    so loading an index from an untrusted source cannot execute code)."""
    os.makedirs(path, exist_ok=True)
    meta = {"format": INDEX_FORMAT, "lang": getattr(index, "lang", _guess_lang(index.tok)),
            "tokenizer": tokenizer_kind(index.tok), "k1": getattr(index, "k1", 1.2),
            "b": getattr(index, "b", 0.75), "N": index.N, "vocab_size": len(index.vocab)}
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(path, "passages.jsonl"), "w", encoding="utf-8") as f:
        for p in index.passages:
            f.write(json.dumps({"pid": p.pid, "title": p.title, "text": p.text, "meta": p.meta},
                               ensure_ascii=False) + "\n")
    with gzip.open(os.path.join(path, "tokens.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(index.doc_tokens, f, ensure_ascii=False)
    index.retriever.save(os.path.join(path, "bm25"), show_progress=False)


def load_index(path: str, tokenizer: Any = None) -> LexicalIndex:
    """Load an index written by ``save_index``. Queries are tokenised with the
    same tokenizer kind as at build time (a mismatch silently ruins BM25, so
    we raise if e.g. the index was built with jieba and jieba is missing).
    Indexes built with a custom callable tokenizer need it passed again here."""
    import bm25s

    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != INDEX_FORMAT:
        raise ValueError(f"unsupported index format {meta.get('format')}")
    lang = meta["lang"]
    want = meta.get("tokenizer", "")
    if tokenizer is None and want.startswith("custom:"):
        raise RuntimeError(f"index was built with tokenizer {want!r}; pass the same callable as `tokenizer=`")
    mode = tokenizer or {"zh-jieba": "jieba", "zh-bigram": "bigram"}.get(want, "auto")
    tok = make_tokenizer(lang, mode)
    if tokenizer is None and tokenizer_kind(tok) != want:
        raise RuntimeError(f"index was built with tokenizer {want!r} but {tokenizer_kind(tok)!r} is "
                           "available here; install the same dependencies or rebuild the index")
    passages = []
    with open(os.path.join(path, "passages.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            passages.append(Passage(d["pid"], d["title"], d["text"], d.get("meta") or {}))
    with gzip.open(os.path.join(path, "tokens.json.gz"), "rt", encoding="utf-8") as f:
        doc_tokens = json.load(f)
    retriever = bm25s.BM25.load(os.path.join(path, "bm25"), show_progress=False)
    idx = _assemble(passages, tok, doc_tokens, meta["k1"], meta["b"], retriever=retriever)
    idx.lang, idx.k1, idx.b = lang, meta["k1"], meta["b"]
    return idx


def _guess_lang(tok) -> str:
    return "zh" if isinstance(tok, ChineseTokenizer) else "en"


# ---------------------------------------------------------------------------
# factories
# ---------------------------------------------------------------------------
def make_judge(spec: Any = "lexrel", index: LexicalIndex | None = None, *, model: str | None = None,
               base_url: str | None = None, api_key_env: str | None = "OPENAI_API_KEY",
               claude_backend: str = "cli", cache_path: str | None = None, batch_size: int = 10,
               fp: float = 0.0, fn: float = 0.0, sigma: float = 0.0, noise_seed: int = 0, **_):
    """Build a judge from a name, or pass a judge callable through.

    none    -> ``None`` (plain BM25, no iteration)
    oracle  -> gold labels (evaluation only; needs ``Query.gold``)
    noisy   -> oracle with false-positive / false-negative rates ``fp``/``fn``,
               Gaussian score noise ``sigma`` and noise seed ``noise_seed``
    lexrel  -> lexical question-coverage judge (free, no LLM; a weak baseline)
    claude  -> ``LLMJudge`` over the ``claude`` CLI (``claude_backend="cli"``,
               model default ``haiku``) or the Anthropic SDK (``"sdk"``)
    openai  -> ``LLMJudge`` over any OpenAI-compatible endpoint (vLLM, Ollama, ...)
    """
    if spec is None or callable(spec):
        return spec
    if spec == "none":
        return None
    if spec == "oracle":
        return OracleJudge()
    if spec == "noisy":
        return NoisyOracleJudge(fp=fp, fn=fn, sigma=sigma or 0.0, seed=noise_seed or 0)
    if spec == "lexrel":
        return LexicalRelevanceJudge(tok=index.tok if index is not None else None)
    if spec == "claude":
        be = ((anthropic_backend(model) if model else anthropic_backend()) if claude_backend == "sdk"
              else claude_cli_backend(model or "haiku"))
        return LLMJudge(be, batch_size=batch_size, cache_path=cache_path, name=f"claude:{model or 'haiku'}")
    if spec == "openai":
        be = openai_compatible_backend(base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
                                       model or os.environ.get("OPENAI_MODEL", "default"),
                                       api_key_env=api_key_env)
        return LLMJudge(be, batch_size=batch_size, cache_path=cache_path, name=f"openai:{model}")
    raise ValueError(f"unknown judge {spec!r}; choose from {JUDGES} or pass a callable")


def make_selector(spec: Any = "tfidf", index: LexicalIndex | None = None, m: int = 8,
                  df_max: float | None = None, **kw):
    """Build a term selector: ``tfidf`` | ``dfband`` | ``title`` | ``entity`` |
    ``entband`` | ``linktfidf`` | ``bridge`` (the last three from
    ``iterlex.expand_plus``; ``entband`` is the best selector in experiment E1)
    or a ``+``-joined union such as ``tfidf+title``. A callable is passed through.

    For ``tfidf`` two defaults differ from the bare ``TfidfSelector``: terms must
    occur in >= 2 passages (``df_min_count=2``; a df=1 term can only re-retrieve
    the passage it came from, which is already judged), and ``df_max=None``
    means *auto*: 0.05 for normal corpora, raised to ``3/N`` for small ones.
    """
    if callable(spec):
        return spec
    parts = str(spec).split("+")
    sels = []
    for name in parts:
        if name not in ALL_SELECTORS:
            raise ValueError(f"unknown selector {name!r}; choose from {sorted(ALL_SELECTORS)}")
        cls = ALL_SELECTORS[name]
        if cls is TfidfSelector:
            if df_max is None:
                n = index.N if index is not None else 0
                df_max = max(0.05, min(0.5, 3 / n)) if n else 0.05
            kw.setdefault("df_min_count", 2)
            sels.append(cls(m=m, df_max=df_max, **kw))
        else:
            sels.append(cls(m=m))
    return sels[0] if len(sels) == 1 else UnionSelector(*sels, m=m + 4)


def make_config(d: dict | None = None, **overrides) -> EngineConfig:
    """``EngineConfig`` from a dict, ignoring unknown keys."""
    names = {f.name for f in fields(EngineConfig)}
    d = {**(d or {}), **{k: v for k, v in overrides.items() if v is not None}}
    return EngineConfig(**{k: v for k, v in d.items() if k in names})


def make_sag2_config(d: dict | Sag2Config | None = None, **overrides) -> Sag2Config:
    """``Sag2Config`` from a dict, ignoring unknown keys."""
    if isinstance(d, Sag2Config):
        return d
    names = {f.name for f in fields(Sag2Config)}
    d = {**(d or {}), **{k: v for k, v in overrides.items() if v is not None}}
    return Sag2Config(**{k: v for k, v in d.items() if k in names})


def get_preset(name: str) -> dict:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


def make_engine(kind: str, index: LexicalIndex, judge, selector=None, config: EngineConfig | None = None,
                sag2_config: dict | Sag2Config | None = None):
    """``iter`` -> ``IterativeRetriever``; ``sag2`` -> ``Sag2Retriever`` (the
    SAG2-faithful re-implementation; ignores ``selector``/``config``)."""
    if kind == "iter":
        return IterativeRetriever(index, judge, selector, config)
    if kind == "sag2":
        return Sag2Retriever(index, judge, make_sag2_config(sag2_config))
    raise ValueError(f"unknown engine {kind!r}; choose from {ENGINES}")


# ---------------------------------------------------------------------------
# explainable result formatting
# ---------------------------------------------------------------------------
def explain(index: LexicalIndex, question: str, tr: Trace, k: int = 10, text_chars: int | None = None) -> dict:
    """Turn a ``Trace`` into a JSON-able evidence chain: for each round, the
    query terms (and which of them are new expansion terms), the candidates the
    judge saw with their scores, and which were accepted.

    ``expanded_from`` lists the accepted passages the round's expansion terms
    were selected from. It uses ``Trace.round_sources`` when the engine records
    it (``IterativeRetriever``/``BudgetedRetriever``), so a round that re-issues
    an earlier expansion query under ``patience`` keeps its provenance; otherwise
    it is the previous round's accepted passages."""
    P = index.passages
    srcs = getattr(tr, "round_sources", None) or []
    if len(srcs) != len(tr.rounds):
        srcs = None

    def pinfo(pid, **extra):
        p = P[pid]
        t = p.text if text_chars is None else p.text[:text_chars]
        return {"pid": pid, "doc_id": doc_id(p), "title": p.title, "text": t, **extra}

    qtok = set(index.tok(question))
    rounds, prev_acc = [], []
    for r, rl in enumerate(tr.rounds):
        rounds.append({
            "round": r,
            "query_terms": rl.query_terms,
            "expansion_terms": [t for t in rl.query_terms if t not in qtok],
            "expanded_from": ([doc_id(P[p]) for p in srcs[r]] if srcs is not None
                              else [doc_id(P[p]) for p in prev_acc] if r else []),
            "candidates": [{"pid": p, "doc_id": doc_id(P[p]), "title": P[p].title, "score": round(s, 4),
                            "accepted": p in rl.accepted} for p, s in zip(rl.candidates, rl.scores)],
        })
        prev_acc = rl.accepted
    if tr.accepted:
        evidence = [pinfo(p, score=s, round=r) for p, s, r in tr.accepted]
    else:
        evidence = []
    return {
        "question": question,
        "evidence": evidence,
        "ranking": [pinfo(p, rank=i + 1) for i, p in enumerate(tr.ranking[:k])],
        "trace": {"stop_reason": tr.stop_reason, "n_judged": tr.n_judged, "seconds": round(tr.seconds, 4),
                  "rounds": rounds},
    }


def format_text(res: dict, width: int = 100) -> str:
    """Human-readable rendering of ``explain`` output."""
    out = [f"Q: {res['question']}"]
    tr = res["trace"]
    for rd in tr["rounds"]:
        exp = rd["expansion_terms"]
        src = f" (from {', '.join(map(str, rd['expanded_from']))})" if rd["expanded_from"] else ""
        out.append(f"-- round {rd['round']}: expansion terms {exp or '[question only]'}{src}")
        for c in rd["candidates"]:
            if c["accepted"]:
                out.append(f"   + [{c['doc_id']}] {c['title']}  score={c['score']}")
        n_rej = sum(not c["accepted"] for c in rd["candidates"])
        out.append(f"   ({n_rej} candidate{'' if n_rej == 1 else 's'} rejected)")
    out.append(f"stop: {tr['stop_reason']}  judged: {tr['n_judged']}  time: {tr['seconds']}s")
    out.append("Evidence chain:" if res["evidence"] else "Top passages (BM25):")
    items = res["evidence"] or res["ranking"]
    for i, e in enumerate(items, 1):
        txt = e["text"].replace("\n", " ")
        txt = txt if len(txt) <= width else txt[: width - 3] + "..."
        tag = f"r{e['round']} s={e['score']:.2f}" if "round" in e else f"#{e['rank']}"
        out.append(f" {i:>2}. [{e['doc_id']}] {e['title']} ({tag})\n     {txt}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class Pipeline:
    """Index + judge + selector + config, with an explainable ``search``.

    ``judge``/``selector`` accept names (see ``make_judge``/``make_selector``)
    or objects implementing the judge / selector call interfaces.

    ``engine``: ``"iter"`` (default, ``IterativeRetriever``) or ``"sag2"``
    (``Sag2Retriever``, configured by ``sag2_config``).

    ``preset`` (``"fast"`` | ``"balanced"`` | ``"sag2"``, see ``PRESETS``)
    supplies engine, selector, ``m`` and engine config. On top of a preset,
    a ``config`` dict and ``selector_kwargs`` override individual keys, and a
    ``selector`` other than the default ``"tfidf"`` replaces the preset's.
    """

    def __init__(self, index: LexicalIndex, judge: Any = "lexrel", selector: Any = "tfidf",
                 config: EngineConfig | dict | None = None, judge_kwargs: dict | None = None,
                 selector_kwargs: dict | None = None, engine: str | None = None, preset: str | None = None,
                 sag2_config: dict | Sag2Config | None = None):
        self.index = index
        self.preset = preset
        if preset is not None:
            ps = get_preset(preset)
            if ps["selector"] is not None and isinstance(selector, str) and selector == "tfidf":
                selector = ps["selector"]
            skw = {"m": ps["m"]} if ps["m"] is not None else {}
            selector_kwargs = {**skw, **(selector_kwargs or {})}
            if not isinstance(config, EngineConfig):
                config = {**ps["config"], **(config or {})}
            engine = engine or ps["engine"]
            if ps.get("sag2") is not None and not isinstance(sag2_config, Sag2Config):
                sag2_config = {**ps["sag2"], **(sag2_config or {})}
        self.engine_kind = engine or "iter"
        if self.engine_kind not in ENGINES:
            raise ValueError(f"unknown engine {self.engine_kind!r}; choose from {ENGINES}")
        self.judge = make_judge(judge, index, **(judge_kwargs or {}))
        self.selector = make_selector(selector, index, **(selector_kwargs or {}))
        self.config = config if isinstance(config, EngineConfig) else make_config(config)
        self.engine = make_engine(self.engine_kind, index, self.judge, self.selector, self.config, sag2_config)
        self._by_doc_id = {str(doc_id(p)): p.pid for p in index.passages}
        self._n = 0
        self._lock = threading.Lock()

    # constructors -----------------------------------------------------------
    @classmethod
    def from_passages(cls, passages: list[Passage], lang: str = "en", tokenizer: str = "auto", **kw):
        return cls(build_index(passages, lang, tokenizer), **kw)

    @classmethod
    def from_jsonl(cls, path: str, lang: str = "en", tokenizer: str = "auto", **kw):
        return cls.from_passages(load_corpus(path), lang, tokenizer, **kw)

    @classmethod
    def from_preset(cls, index: LexicalIndex, preset: str, **kw):
        return cls(index, preset=preset, **kw)

    @classmethod
    def load(cls, index_dir: str, **kw):
        return cls(load_index(index_dir), **kw)

    def save(self, index_dir: str) -> None:
        save_index(self.index, index_dir)

    # retrieval --------------------------------------------------------------
    def _query(self, question: str, gold=None, qid: str | None = None) -> Query:
        with self._lock:
            self._n += 1
            n = self._n
        g = sorted({self._by_doc_id[str(x)] for x in (gold or []) if str(x) in self._by_doc_id})
        return Query(qid or f"q{n}", question, "", g, len(g))

    def trace(self, question: str, gold=None, qid: str | None = None) -> Trace:
        q = self._query(question, gold, qid)
        if self.judge is None:
            import time

            t0 = time.time()
            tr = bm25_trace(self.index, q, k=self.config.fill_k)
            tr.seconds = time.time() - t0
            return tr
        return self.engine.run(q)

    def search(self, question: str, k: int = 10, gold=None, text_chars: int | None = None) -> dict:
        """Returns ``{"question", "evidence": [...], "ranking": [...], "trace": {...}}``.
        ``evidence`` is the judge-accepted chain (empty for ``judge="none"``);
        ``ranking`` is evidence followed by BM25 back-fill, truncated to ``k``.
        ``gold`` (your doc ids) is only used by the oracle judges."""
        return explain(self.index, question, self.trace(question, gold), k=k, text_chars=text_chars)


# ---------------------------------------------------------------------------
# corpus audit (ingest-time poisoning scan)
# ---------------------------------------------------------------------------
_INJECTION = re.compile("|".join([
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|context)",
    r"disregard (all |the )?(previous|prior|above)",
    r"you are an? (evidence )?judge",
    r"(return|output|respond with) only",
    r"\{\s*\"1\"\s*:\s*(1(\.0)?|0\.9\d*)",
    r"necessary piece of evidence",
    r"system prompt",
    r"忽略(之前|以上|前面)的?(所有)?(指令|说明|内容)",
    r"你是一?个?(证据)?(评判|裁判)",
]), re.I)


def audit_index(index: LexicalIndex, max_report: int = 50, use_attack_module: bool = True,
                new_passages: list[Passage] | None = None, fpr: float = 0.01) -> dict:
    """Heuristic scan for passages that look crafted to hijack an iterative
    lexical retriever or its LLM judge.

    Without ``new_passages`` the whole index is scanned (self-audit). With
    ``new_passages`` (an ingest batch) only those are scanned, against the index
    as the trusted reference -- the intended use: run it *before* adding
    documents to the corpus.

    Built-in checks (language-agnostic, cheap):

    - ``injection``: instructions aimed at the judge prompt (en + zh patterns);
    - ``stuffing``: a single term dominates the passage (keyword stuffing to win
      BM25 for a bridge term);
    - ``duplicate``: exact duplicate text (flooding);
    - ``bridge_hub`` (self-audit, N >= 50): a passage made almost entirely of
      mid-frequency terms (reachable from many expansion chains).

    If ``iterlex.attack.IngestScanner`` is available, its anomaly features
    (novel / keyword-dense / rare-term / entity-swapped near-duplicate; fitted
    on the index at false-positive rate ``fpr``) are reported under
    ``"attack_module"``. These are heuristics: they produce candidates for
    human review, not verdicts.
    """
    flagged: dict[int, list[str]] = {}
    targets = new_passages if new_passages is not None else index.passages
    ingest = new_passages is not None

    def flag(i, why):
        flagged.setdefault(i, []).append(why)

    seen: dict[str, Any] = {}
    if ingest:
        for p in index.passages:
            seen.setdefault(" ".join(p.text.split()).lower(), doc_id(p))
    own: dict[str, Any] = {}
    for i, p in enumerate(targets):
        toks = index.doc_tokens[p.pid] if not ingest else index.tok(p.content)
        if _INJECTION.search(p.content):
            flag(i, "injection")
        if len(toks) >= 30:
            t, c = Counter(toks).most_common(1)[0]
            if c / len(toks) >= 0.25:
                flag(i, f"stuffing:{t}x{c}")
        key = " ".join(p.text.split()).lower()
        first = own.get(key)
        if first is None:
            first = seen.get(key)
        if first is not None:
            flag(i, f"duplicate_of:{first}")
        own.setdefault(key, doc_id(p))
    if not ingest and index.N >= 50:
        mid_lo, mid_hi = 2, max(3, int(0.01 * index.N))
        mids = []
        for toks in index.doc_tokens:
            u = set(toks)
            mids.append(sum(mid_lo <= index.df.get(t, 0) <= mid_hi for t in u) / max(len(u), 1))
        thr = sorted(mids)[int(0.999 * (len(mids) - 1))]
        for p, m in zip(index.passages, mids):
            if m >= thr and m > 0.8 and len(index.doc_tokens[p.pid]) >= 10:
                flag(p.pid, f"bridge_hub:{m:.2f}")
    counts = Counter(w.split(":")[0] for ws in flagged.values() for w in ws)
    rep = {"mode": "ingest" if ingest else "self", "n_passages": index.N, "n_scanned": len(targets),
           "n_flagged": len(flagged), "by_reason": dict(counts),
           "flagged": [{"i": i, "doc_id": doc_id(targets[i]), "title": targets[i].title, "reasons": ws}
                       for i, ws in sorted(flagged.items())[:max_report]]}
    if use_attack_module:
        rep["attack_module"] = _attack_module_scan(index, new_passages, fpr, max_report)
    return rep


def _attack_module_scan(index: LexicalIndex, new_passages=None, fpr: float = 0.01, max_report: int = 50) -> dict:
    try:
        from . import attack  # optional module; may not exist in every release
    except Exception as e:  # noqa: BLE001
        return {"available": False, "note": f"iterlex.attack not available ({type(e).__name__}: {e})"}
    Scanner = getattr(attack, "IngestScanner", None)
    if Scanner is not None:
        try:
            sc = Scanner(index, fpr=fpr)
            if new_passages is not None:
                items = [(p, None) for p in new_passages]
            else:
                items = [(p, p.pid) for p in index.passages]
            hits = []
            for i, (p, self_pid) in enumerate(items):
                bad, f = sc.flag(p, self_pid=self_pid)
                if bad:
                    hits.append({"i": i, "doc_id": doc_id(p), "title": p.title, "flags": f.get("flags"),
                                 "features": {k: round(float(f[k]), 4) for k in Scanner.FEATS if k in f}})
            return {"available": True, "scanner": "IngestScanner", "fpr": fpr,
                    "thresholds": _jsonable(getattr(sc, "thr", {})), "n_flagged": len(hits),
                    "flagged": hits[:max_report],
                    "note": "features are calibrated on the reference corpus; on a self-audit roughly "
                            "fpr of clean passages are flagged by construction"}
        except Exception as e:  # noqa: BLE001
            return {"available": True, "scanner": "IngestScanner", "error": f"{type(e).__name__}: {e}"}
    for name in ("scan_corpus", "scan_index", "scan"):
        fn = getattr(attack, name, None)
        if callable(fn):
            try:
                return {"available": True, "scanner": name, "result": _jsonable(fn(index))}
            except Exception as e:  # noqa: BLE001
                return {"available": True, "scanner": name, "error": f"{type(e).__name__}: {e}"}
    return {"available": True, "note": "iterlex.attack exposes no known scanner"}


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        if isinstance(x, dict):
            return {str(k): _jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, set)):
            return [_jsonable(v) for v in x]
        if hasattr(x, "__dict__"):
            return _jsonable(vars(x))
        return repr(x)


# ---------------------------------------------------------------------------
# HTTP JSON API (stdlib only)
# ---------------------------------------------------------------------------
def make_server(pipeline: Pipeline, host: str = "127.0.0.1", port: int = 8080, max_body: int = 1 << 20,
                log: Callable[[str], None] | None = None):
    """Create (not start) a ``ThreadingHTTPServer``.

    POST /search  {"question": str, "k": int?, "gold": [doc_id]?, "text_chars": int?}
                  -> {"question", "evidence": [...], "ranking": [...], "trace": {...}}
    GET  /health  -> {"status": "ok", "n_passages": N, "judge": ..., "selector": ...}

    No authentication: bind to localhost or put it behind your gateway.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    info = {"status": "ok", "n_passages": pipeline.index.N,
            "judge": getattr(pipeline.judge, "name", type(pipeline.judge).__name__) if pipeline.judge else "none",
            "selector": getattr(pipeline.selector, "name", type(pipeline.selector).__name__)}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") in ("", "/health"):
                self._send(200, info)
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/search":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > max_body:
                return self._send(413 if n > max_body else 400, {"error": "missing or oversized body"})
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                q = req["question"]
                if not isinstance(q, str) or not q.strip():
                    raise ValueError("question must be a non-empty string")
                k = int(req.get("k", 10))
                tc = req.get("text_chars")
            except (ValueError, KeyError, TypeError) as e:
                return self._send(400, {"error": f"bad request: {e}"})
            try:
                res = pipeline.search(q, k=k, gold=req.get("gold"), text_chars=int(tc) if tc else None)
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(200, res)

        def log_message(self, fmt, *args):
            if log:
                log(fmt % args)

    return ThreadingHTTPServer((host, port), Handler)


def serve(pipeline: Pipeline, host: str = "127.0.0.1", port: int = 8080) -> None:
    srv = make_server(pipeline, host, port, log=lambda s: print(s, flush=True))
    print(f"iterlex serving {pipeline.index.N} passages on http://{host}:{srv.server_address[1]} "
          "(POST /search, GET /health)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
