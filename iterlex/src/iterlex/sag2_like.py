"""SAG2-faithful iterative lexical retriever (re-implementation on ``LexicalIndex``).

Mirrors ``search_sag2`` / ``CorpusIndex.expansion_terms`` / ``retrieve_expansion``
of Zleap-AI/SAG-Benchmark ``sag2/scripts/sag2.py`` (arXiv 2610.22588):

hop 0 : BM25(question) top ``candidate_k`` (100); the top 5 are "protected";
        the judge scores all of them.
seeds : top ``seed_k`` (10) retained passages by judge score not yet expanded.
terms : tokens + capitalised multi-word name phrases of each seed, scored
        (1+ln tf) * idf * (1 + context) * (0.5 + 0.5*s_seed/max_s)
        where context = max over seed sentences containing the term of the sum of
        idf of original-question tokens in that sentence; terms all of whose
        tokens are question tokens, or with df=0, are dropped; best score over
        seeds; top ``expansion_term_limit`` (20).
hop>=1: for every term, BM25(all terms OR question) restricted to passages that
        contain the term, excluding already judged passages; the per-term lists
        are interleaved round-robin by rank, deduplicated, up to ``candidate_k``.
        Pool = protected + carried seeds + new candidates. At hop 2 the pool is
        rebuilt as (previously scored history) + at most 20 incoming new ones.
stop  : fixed ``max_hops`` (2) expansion rounds (early exit only if no seeds /
        terms / candidates).
final : last scored pool sorted by (-judge score, -fusion score, pid);
        optional greedy DPP reorder of the top 10 (``cfg.dpp``).

Fidelity caveats (index differences, not algorithm differences):
- no per-field BM25 weights (SAG2: title 2, heading 2, body 1); content = title+text;
- our tokenizer stems and uses a larger stopword list (SAG2: jieba, no stemming);
- phrase terms are matched as a conjunction of their tokens (no adjacency check),
  and their df is the conjunctive document count;
- BM25 scoring of the ranking expression uses the de-duplicated union of tokens
  (FTS5 scores each OR-ed phrase); bm25s idf variant instead of FTS5's;
- no name-phrase "repair"/title-phrase back-off; the judge is called once per
  hop on the whole pool (no 64k-token batching) and the evidence context is
  passed through ``judge(question, evidence, pool, query)``.

Hidden passages: this engine reads BM25 scores and postings directly (not via
``search_tokens``), so pids the index declares hidden (``excluded_pids``, see
``index.hidden_pids``; e.g. ``attack.ExcludingIndex``) are removed explicitly
from every candidate list; they are never judged or ranked. Corpus statistics
(df / idf used for term scoring) remain those of the full index.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .data import Passage, Query
from .engine import RoundLog, Trace
from .index import LexicalIndex, hidden_pids

_UP = "A-ZÀ-ÖØ-ÞĀ-Ž"  # ASCII + Latin-1/Latin Extended-A capitals (``regex`` not required)
_NAME_WORD = rf"(?:[{_UP}]\.|[{_UP}][^\W\d_]*(?:[-’'][{_UP}][^\W\d_]*)*)"
NAMES = re.compile(rf"(?<![^\W_]){_NAME_WORD}(?:[ \t]+{_NAME_WORD})+(?![^\W_])")
SENTENCES = re.compile(r"(?<!\b[A-Z])[.!?]\s+|[。！？]+\s*|\n+")


@dataclass
class Sag2Config:
    candidate_k: int = 100
    seed_k: int = 10
    max_hops: int = 2
    expansion_term_limit: int = 20
    protected_k: int = 5
    hop2_incoming_cap: int = 20
    hop2_evidence_k: int = 10
    tau: float = 0.5            # only for Trace.accepted (ranking does not threshold)
    dpp: bool = False           # greedy DPP reorder of the final top 10
    max_query_tokens: int = 80  # SAG2: OR of up to 80 unique question tokens


class Sag2Retriever:
    def __init__(self, index: LexicalIndex, judge, cfg: Sag2Config | None = None):
        self.index, self.judge = index, judge
        self.cfg = cfg or Sag2Config()
        self._postings: dict[str, np.ndarray] | None = None
        self._doc_sets: list[set[str]] | None = None

    # ------------------------------------------------------------------ index helpers
    def _post(self, tok: str) -> np.ndarray:
        if self._postings is None:
            post: dict[str, list[int]] = {}
            for pid, toks in enumerate(self.index.doc_tokens):
                for t in set(toks):
                    post.setdefault(t, []).append(pid)
            self._postings = {t: np.asarray(v, dtype=np.int64) for t, v in post.items()}
        return self._postings.get(tok, np.zeros(0, dtype=np.int64))

    def _term_docs(self, term: tuple[str, ...]) -> np.ndarray:
        docs = self._post(term[0])
        for t in term[1:]:
            if docs.size == 0:
                break
            docs = np.intersect1d(docs, self._post(t), assume_unique=True)
        return docs

    def _df(self, term: tuple[str, ...]) -> int:
        if len(term) == 1:
            return self.index.df.get(term[0], 0)
        return int(self._term_docs(term).size)

    def _idf_n(self, n: int) -> float:
        N = self.index.N
        return math.log(1 + (N - n + 0.5) / (n + 0.5))

    def _scores(self, tokens: list[str]) -> np.ndarray | None:
        idx = self.index
        ids = [idx.vocab[t] for t in dict.fromkeys(tokens) if t in idx.vocab]
        if not ids:
            return None
        return idx.retriever.get_scores(ids)

    # ------------------------------------------------------------------ retrieval
    def _retrieve(self, q_tokens: list[str], excluded: set[int], k: int) -> list[int]:
        s = self._scores(q_tokens)
        if s is None:
            return []
        s = s.copy()
        hidden = hidden_pids(self.index)
        if hidden:
            excluded = set(excluded) | hidden
        if excluded:
            s[list(excluded)] = -np.inf
        order = np.argsort(-s, kind="stable")[:k]
        return [int(i) for i in order if np.isfinite(s[i]) and s[i] > 0]

    def expansion_terms(self, q_tokens: list[str], seeds: list[tuple[Passage, float]], limit: int):
        tok = self.index.tok
        original = set(q_tokens)
        max_score = max([0.0, *(s for _, s in seeds)])
        ranked: dict[tuple[str, ...], dict] = {}
        for seed, s_seed in seeds:
            sentences = []
            for text in SENTENCES.split(seed.content):
                if not text:
                    continue
                ungrouped, end, names = "", 0, []
                for m in NAMES.finditer(text):
                    t = tuple(tok(m.group(0)))
                    if t:
                        names.append(t if len(t) > 1 else t)
                    ungrouped += text[end:m.start()] + " "
                    end = m.end()
                words = [(w,) for w in tok(ungrouped + text[end:])] + names
                sentences.append((text, words))
            counts = Counter(w for _, ws in sentences for w in ws)
            context_scores: dict[tuple[str, ...], float] = {}
            for text, words in sentences:
                ctx = sum(self.index.idf(t) for t in dict.fromkeys(tok(text)) if t in original)
                for w in words:
                    context_scores[w] = max(context_scores.get(w, 0.0), ctx)
            weight = 0.5 + 0.5 * (s_seed / max_score if max_score > 0 else 0.0)
            for term, tf in counts.items():
                if all(w in original for w in term):
                    continue
                df = self._df(term)
                if df == 0:
                    continue
                unweighted = (1 + math.log(tf)) * self._idf_n(df) * (1 + context_scores[term])
                score = unweighted * weight
                if term not in ranked or score > ranked[term]["score"]:
                    ranked[term] = {"term": term, "score": score, "df": df, "tf": tf,
                                    "context": context_scores[term], "seed": seed.pid}
        out = sorted(ranked.values(), key=lambda d: (-d["score"], " ".join(d["term"])))
        return out[:limit]

    def retrieve_expansion(self, q_tokens, terms, excluded: set[int], limit: int) -> list[int]:
        all_tokens = [t for d in terms for t in d["term"]] + q_tokens
        base = self._scores(all_tokens)
        if base is None:
            return []
        hidden = hidden_pids(self.index)
        if hidden:
            excluded = set(excluded) | hidden
        excl = np.asarray(sorted(excluded), dtype=np.int64)
        lists = []
        for d in terms:
            docs = self._term_docs(d["term"])
            if excl.size:
                docs = np.setdiff1d(docs, excl, assume_unique=True)
            if docs.size == 0:
                lists.append([])
                continue
            sc = base[docs]
            order = np.lexsort((docs, -sc))[:limit]  # score desc, pid asc
            lists.append([int(docs[i]) for i in order])
        hits, seen = [], set()
        for rank in range(limit):
            for rows in lists:
                if rank >= len(rows) or rows[rank] in seen:
                    continue
                seen.add(rows[rank])
                hits.append(rows[rank])
                if len(hits) == limit:
                    return hits
        return hits

    # ------------------------------------------------------------------ DPP
    def _dpp(self, pids: list[int], scores: dict[int, float]) -> list[int]:
        idx = self.index
        vecs = []
        for p in pids:
            c = Counter(idx.doc_tokens[p])
            v = {t: (1 + math.log(n)) * idx.idf(t) for t, n in c.items()}
            nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            vecs.append({t: x / nrm for t, x in v.items()})
        s = [scores[p] for p in pids]
        n = len(pids)
        if n == 0 or max(s) <= 0:
            return pids
        K = [[s[i] * s[j] * sum(x * vecs[j].get(t, 0.0) for t, x in vecs[i].items()) for j in range(n)]
             for i in range(n)]
        res = [x * x for x in s]
        tol = n * math.ulp(max(res))
        coef, remaining, order = [[] for _ in range(n)], list(range(n)), []
        while remaining:
            w = max(remaining, key=lambda i: res[i])
            if res[w] <= tol:
                order.extend(remaining)
                break
            order.append(w)
            remaining.remove(w)
            den = math.sqrt(res[w])
            for i in remaining:
                proj = (K[w][i] - sum(a * b for a, b in zip(coef[w], coef[i]))) / den
                coef[i].append(proj)
                res[i] = max(0.0, res[i] - proj * proj)
        return [pids[i] for i in order]

    # ------------------------------------------------------------------ main loop
    def run(self, query: Query) -> Trace:
        t0 = time.time()
        cfg, idx = self.cfg, self.index
        tr = Trace(query.qid)
        q_tokens = list(dict.fromkeys(idx.tok(query.question)))[: cfg.max_query_tokens]
        P = idx.passages
        fusion: dict[int, float] = {}
        latest: dict[int, float] = {}       # pid -> most recent judge score
        retained: dict[int, float] = {}     # last scored pool
        carried: dict[int, None] = {}
        protected: list[int] = []
        expanded: set[int] = set()
        seen: set[int] = set(hidden_pids(idx))  # hidden pids are never candidates
        frontier: list[int] = []

        def ranked() -> list[int]:
            return sorted(retained, key=lambda p: (-retained[p], -fusion.get(p, 0.0), p))

        stop = "max_rounds"
        for hop in range(cfg.max_hops + 1):
            if not q_tokens or (hop and not frontier):
                stop = "no_query" if not q_tokens else "no_frontier"
                break
            terms = []
            if hop:
                terms = self.expansion_terms(q_tokens, [(P[p], latest[p]) for p in frontier],
                                             cfg.expansion_term_limit)
                if not terms:
                    stop = "no_terms"
                    break
                hits = self.retrieve_expansion(q_tokens, terms, seen, cfg.candidate_k)
            else:
                hits = self._retrieve(q_tokens, seen, cfg.candidate_k)
            if not hits:
                stop = "no_candidates"
                break
            for i, p in enumerate(hits):
                fusion[p] = 1.0 / (61 + i)
            if hop == 0:
                protected = hits[: cfg.protected_k]
            carried.update(dict.fromkeys(frontier))
            if hop:
                pool = list(dict.fromkeys([*protected, *carried, *hits]))
                evidence_ids = list(dict.fromkeys([*carried, *hits[: cfg.seed_k]]))
            else:
                pool, evidence_ids = list(hits), []
            if hop == 2:
                carried_c = [p for p in pool if p in latest]
                incoming = [p for p in pool if p not in latest][: cfg.hop2_incoming_cap]
                previous = sorted(latest, key=lambda p: (-latest[p], p))
                history = list(dict.fromkeys([*carried_c, *previous]))
                pool = history[: len(pool) - len(incoming)] + incoming
                evidence_ids = ranked()[: cfg.hop2_evidence_k]
            cands = [P[p] for p in pool]
            scores = self.judge(query.question, [P[p] for p in evidence_ids], cands, query)
            tr.n_judged += len(cands)
            for p, s in zip(pool, scores):
                latest[p] = float(s)
            retained = {p: float(s) for p, s in zip(pool, scores)}
            seen.update(retained)
            tr.rounds.append(RoundLog({" ".join(d["term"]): round(d["score"], 3) for d in terms},
                                      list(pool), [float(s) for s in scores],
                                      [p for p, s in zip(pool, scores) if s >= cfg.tau]))
            frontier = [p for p in ranked() if p not in expanded][: cfg.seed_k]
            expanded.update(frontier)
        final = ranked()[: cfg.candidate_k]
        if cfg.dpp:
            final = self._dpp(final[:10], retained) + final[10:]
        tr.ranking = final
        tr.accepted = [(p, retained[p], 0) for p in final if retained[p] >= cfg.tau]
        tr.stop_reason = stop
        tr.seconds = time.time() - t0
        return tr

    __call__ = run
