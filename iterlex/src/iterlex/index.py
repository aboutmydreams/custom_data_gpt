"""BM25 index with corpus statistics exposed (df / idf), so term selectors and
defences can use them. Backed by ``bm25s`` (sparse, CPU, millisecond search)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .data import Passage
from .tokenize import get_tokenizer


def hidden_pids(index) -> frozenset[int]:
    """The pids ``index`` declares hidden (see ``LexicalIndex.excluded_pids``).

    Every engine (``IterativeRetriever``, ``BudgetedRetriever``,
    ``Sag2Retriever``, ``bm25_trace``, ``rerank_trace``) calls this once per
    query and never judges or ranks a returned pid, whatever path it uses to
    reach the index (``search_tokens`` or raw BM25 scores / postings). Objects
    without the attribute hide nothing."""
    ex = getattr(index, "excluded_pids", None)
    return frozenset(ex) if ex else frozenset()


class LexicalIndex:
    #: Hidden passages (permission filtering / quarantine). A set of pids that
    #: must never be a candidate or appear in a ranking; corpus statistics
    #: (N, df, idf) still include them. Empty by default. Any index-like object
    #: (e.g. ``attack.ExcludingIndex``, or your own wrapper) can declare hidden
    #: pids through this attribute; all engines honour it at candidate time
    #: (see ``hidden_pids``), and ``search_tokens``/``search`` exclude them.
    #: The set is read at the start of each query, so it may be updated between
    #: queries.
    excluded_pids: frozenset[int] = frozenset()

    #: default tie-breaking of ``search_tokens``. False (legacy): equal scores
    #: come out in ``argpartition`` order, which can depend on ``k``. True:
    #: ties are broken by ascending pid, so the result for ``k`` is always a
    #: prefix of the result for any larger ``k``.
    stable_ties: bool = False

    def __init__(self, passages: list[Passage], lang: str = "en", k1: float = 1.2, b: float = 0.75,
                 stable_ties: bool = False):
        import bm25s

        if stable_ties:
            self.stable_ties = True

        self.passages = passages
        self.tok = get_tokenizer(lang)
        self.doc_tokens = [self.tok(p.content) for p in passages]
        self.vocab: dict[str, int] = {}
        ids = []
        for toks in self.doc_tokens:
            ids.append([self.vocab.setdefault(t, len(self.vocab)) for t in toks])
        self.df = Counter()
        for toks in self.doc_tokens:
            self.df.update(set(toks))
        self.N = len(passages)
        self.retriever = bm25s.BM25(k1=k1, b=b)
        self.retriever.index(bm25s.tokenization.Tokenized(ids=ids, vocab=self.vocab), show_progress=False)

    # --- statistics -------------------------------------------------------
    def idf(self, term: str) -> float:
        """Lucene-style idf on the *analysed* (stemmed) term."""
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def df_ratio(self, term: str) -> float:
        return self.df.get(term, 0) / max(self.N, 1)

    def is_visible(self, pid: int) -> bool:
        """False for pids declared hidden through ``excluded_pids``."""
        return pid not in self.excluded_pids

    # --- search -----------------------------------------------------------
    def search_tokens(self, tokens: list[str], k: int = 10, exclude: set[int] | None = None,
                      weights: dict[str, float] | None = None,
                      stable_ties: bool | None = None) -> list[tuple[int, float]]:
        """Search with analysed tokens. ``weights`` repeats terms to emulate
        per-term boosts (integer-rounded), which bm25s does not natively support.
        ``stable_ties`` (default: the index attribute, False) orders equal
        scores by pid, independently of ``k``."""
        exclude = exclude or set()
        if self.excluded_pids:
            exclude = set(exclude) | set(self.excluded_pids)
        q = []
        for t in tokens:
            if t in self.vocab:
                rep = max(1, int(round(weights.get(t, 1.0)))) if weights else 1
                q += [self.vocab[t]] * rep
        if not q:
            return []
        scores = self.retriever.get_scores(q)
        if exclude:
            scores = scores.copy()
            scores[list(exclude)] = -np.inf
        kk = min(k, self.N)
        if kk > 0 and (self.stable_ties if stable_ties is None else stable_ties):
            # every pid scoring >= the k-th best score, sorted by (-score, pid)
            kth = np.partition(-scores, kk - 1)[kk - 1]
            pool = np.flatnonzero(-scores <= kth)
            top = pool[np.lexsort((pool, -scores[pool]))][:kk]
        else:
            top = np.argpartition(-scores, kk - 1)[:kk]
            top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0 and np.isfinite(scores[i])]

    def search(self, text: str, k: int = 10, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        return self.search_tokens(self.tok(text), k, exclude)
