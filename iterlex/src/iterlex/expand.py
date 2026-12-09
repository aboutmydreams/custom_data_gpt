"""Term selectors: choose expansion terms from newly accepted evidence.

    selector(question, new_evidence: list[Passage], index, used: set[str]) -> dict[term, weight]

Terms are *analysed* tokens (as produced by the index tokenizer), so they can be
fed straight into ``LexicalIndex.search_tokens``.
"""
from __future__ import annotations

import re
from collections import Counter

from .data import Passage  # noqa: F401  (re-exported for selector authors)

_CAP = re.compile(r"\b([A-Z][a-zA-Z0-9\-]+(?:\s+(?:of|the|de|van|von|and)?\s*[A-Z][a-zA-Z0-9\-]+)*)")


class TfidfSelector:
    """Top-m terms of the new evidence by tf*idf, excluding question terms and
    terms already used. ``df_max`` drops overly common terms (df ratio)."""

    name = "tfidf"

    def __init__(self, m: int = 8, df_max: float = 0.05, df_min_count: int = 1, exclude_question: bool = True):
        self.m, self.df_max, self.df_min, self.exq = m, df_max, df_min_count, exclude_question

    def __call__(self, question, new_evidence, index, used):
        qt = set(index.tok(question)) if self.exq else set()
        tf = Counter()
        for p in new_evidence:
            tf.update(index.tok(p.content))
        scored = []
        for t, c in tf.items():
            if t in qt or t in used:
                continue
            dfc = index.df.get(t, 0)
            if dfc < self.df_min or index.df_ratio(t) > self.df_max:
                continue
            scored.append((c * index.idf(t), t))
        scored.sort(reverse=True)
        return {t: 1.0 for _, t in scored[: self.m]}


class DFBandSelector(TfidfSelector):
    """Only keep terms whose df lies in [df_lo, df_hi] documents: rare-enough to
    be discriminative, common-enough to connect to *other* passages (a term with
    df=1 can only retrieve the passage it came from)."""

    name = "dfband"

    def __init__(self, m: int = 8, df_lo: int = 2, df_hi_ratio: float = 0.01):
        super().__init__(m=m, df_max=df_hi_ratio, df_min_count=df_lo)


class TitleSelector:
    """Use titles of accepted evidence (entity pivot) — wiki-style corpora."""

    name = "title"

    def __init__(self, m: int = 8):
        self.m = m

    def __call__(self, question, new_evidence, index, used):
        out = {}
        for p in new_evidence:
            for t in index.tok(p.title):
                if t not in used and len(out) < self.m:
                    out[t] = 1.0
        return out


class EntitySelector:
    """Capitalised spans (cheap NER) from new evidence, not present in the question."""

    name = "entity"

    def __init__(self, m: int = 8, max_spans: int = 6):
        self.m, self.max_spans = m, max_spans

    def __call__(self, question, new_evidence, index, used):
        qt = set(index.tok(question))
        spans = Counter()
        for p in new_evidence:
            spans.update(s.strip() for s in _CAP.findall(p.text))
        out = {}
        for span, _ in spans.most_common():
            toks = [t for t in index.tok(span) if t not in qt and t not in used]
            if not toks:
                continue
            for t in toks:
                if len(out) < self.m:
                    out[t] = 1.0
            if len(out) >= self.m:
                break
        return out


class UnionSelector:
    def __init__(self, *sels, m: int = 12):
        self.sels, self.m = sels, m
        self.name = "+".join(s.name for s in sels)

    def __call__(self, question, new_evidence, index, used):
        out = {}
        for s in self.sels:
            for t, w in s(question, new_evidence, index, used).items():
                if len(out) < self.m:
                    out[t] = max(out.get(t, 0), w)
        return out


SELECTORS = {"tfidf": TfidfSelector, "dfband": DFBandSelector, "title": TitleSelector, "entity": EntitySelector}
