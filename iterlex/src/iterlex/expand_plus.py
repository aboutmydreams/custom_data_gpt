"""Additional term selectors found useful in experiment E1 (oracle-judge headroom
study). Same interface as ``iterlex.expand``:

    selector(question, new_evidence, index, used) -> dict[term, weight]

- LinkTfidfSelector  tf*idf over the new evidence, restricted to *linking* terms:
                     df within [2, df_hi*N] and occurring in at least one passage
                     outside the new evidence (a term that only occurs in the
                     passages we already hold cannot retrieve anything new).
- BridgeSelector     LinkTfidf + a corpus look-ahead: a term is boosted when some
                     passage it would retrieve (outside the evidence) also covers
                     the question's (idf-weighted) terms -- the typical signature
                     of a bridge entity that links evidence hop i to hop i+1.
                     Uses only the question and corpus statistics (no labels).
- EntityBandSelector capitalised spans (cheap NER) restricted to linking terms,
                     back-filled by LinkTfidf up to ``m`` terms.
"""
from __future__ import annotations

import re
from collections import Counter

_CAP = re.compile(r"\b([A-Z][a-zA-Z0-9\-]+(?:\s+(?:of|the|de|van|von|and)?\s*[A-Z][a-zA-Z0-9\-]+)*)")


def _postings(index, df_hi_count):
    """term -> list of pids, only for terms with df <= df_hi_count (cached on index)."""
    key = ("_xp_postings", df_hi_count)
    cache = index.__dict__.setdefault("_xp_cache", {})
    if key not in cache:
        post = {}
        for pid, toks in enumerate(index.doc_tokens):
            for t in set(toks):
                if index.df.get(t, 0) <= df_hi_count:
                    post.setdefault(t, []).append(pid)
        cache[key] = post
    return cache[key]


def _doc_sets(index):
    cache = index.__dict__.setdefault("_xp_cache", {})
    if "sets" not in cache:
        cache["sets"] = [set(t) for t in index.doc_tokens]
    return cache["sets"]


class LinkTfidfSelector:
    name = "linktfidf"

    def __init__(self, m: int = 8, df_hi: float = 0.01, df_lo: int = 2):
        self.m, self.df_hi, self.df_lo = m, df_hi, df_lo

    def _candidates(self, question, new_evidence, index, used):
        qt = set(index.tok(question))
        ev = {p.pid for p in new_evidence}
        hi = max(self.df_lo, int(self.df_hi * index.N))
        post = _postings(index, hi)
        tf = Counter()
        for p in new_evidence:
            tf.update(index.tok(p.content))
        out = []
        for t, c in tf.items():
            if t in qt or t in used:
                continue
            d = index.df.get(t, 0)
            if d < self.df_lo or d > hi:
                continue
            ext = [x for x in post.get(t, ()) if x not in ev]
            if not ext:
                continue
            out.append((t, c, ext))
        return qt, out

    def __call__(self, question, new_evidence, index, used):
        _, cands = self._candidates(question, new_evidence, index, used)
        scored = sorted(((c * index.idf(t), t) for t, c, _ in cands), reverse=True)
        return {t: 1.0 for _, t in scored[: self.m]}


class BridgeSelector(LinkTfidfSelector):
    name = "bridge"

    def __init__(self, m: int = 8, df_hi: float = 0.01, beta: float = 2.0, max_post: int = 200):
        super().__init__(m=m, df_hi=df_hi)
        self.beta, self.max_post = beta, max_post

    def __call__(self, question, new_evidence, index, used):
        qt, cands = self._candidates(question, new_evidence, index, used)
        if not cands:
            return {}
        sets = _doc_sets(index)
        qw = {t: index.idf(t) for t in qt}
        qsum = sum(qw.values()) or 1.0
        scored = []
        for t, c, ext in cands:
            best = 0.0
            for d in ext[: self.max_post]:
                s = sum(w for q, w in qw.items() if q in sets[d]) / qsum
                if s > best:
                    best = s
            scored.append((c * index.idf(t) * (1 + self.beta * best), t))
        scored.sort(reverse=True)
        return {t: 1.0 for _, t in scored[: self.m]}


class EntityBandSelector(LinkTfidfSelector):
    name = "entband"

    def __call__(self, question, new_evidence, index, used):
        _, cands = self._candidates(question, new_evidence, index, used)
        ok = {t: c * index.idf(t) for t, c, _ in cands}
        spans = Counter()
        for p in new_evidence:
            spans.update(s.strip() for s in _CAP.findall(p.content))
        ent = Counter()
        for span, n in spans.items():
            for t in index.tok(span):
                if t in ok:
                    ent[t] += n
        out = {}
        for t, _ in sorted(ent.items(), key=lambda x: (-x[1] * ok[x[0]], x[0])):
            if len(out) < self.m:
                out[t] = 1.0
        for _, t in sorted(((s, t) for t, s in ok.items()), reverse=True):
            if len(out) >= self.m:
                break
            out.setdefault(t, 1.0)
        return out


PLUS_SELECTORS = {"linktfidf": LinkTfidfSelector, "bridge": BridgeSelector, "entband": EntityBandSelector}


def make(spec: str, m: int = 8):
    """'bridge', 'bridge:beta=4', 'linktfidf:df_hi=0.02', ..."""
    name, _, args = spec.partition(":")
    if name not in PLUS_SELECTORS:
        raise ValueError(f"unknown selector {spec}")
    kw = {}
    for kv in filter(None, args.split(",")):
        k, v = kv.split("=")
        kw[k] = float(v) if "." in v else int(v)
    return PLUS_SELECTORS[name](m=m, **kw)
