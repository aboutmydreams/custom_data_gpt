"""Corpus-poisoning attacks on (and defences for) iterative lexical retrieval.

Threat model
------------
The retriever is the SAG2-style loop of :mod:`iterlex.engine`: BM25 -> judge
accepts evidence -> expansion terms are drawn from accepted passages -> next BM25
round. The attacker may *insert* ``k`` documents into the corpus; it cannot alter
the judge, the queries, or existing documents. The new attack surface (relative
to single-shot RAG poisoning such as PoisonedRAG) is the query-time expansion
chain: a document that is accepted -- or, for some selectors, merely retrieved --
injects terms that steer the *later* BM25 rounds towards attacker content.

Contents
--------
- :class:`PoisonedIndex`      LexicalIndex over corpus + injected docs (pid of
                              injected doc i is ``len(corpus) + i``); reuses the
                              clean index's tokenisation so a rebuild is ~0.5 s.
- :class:`ExcludingIndex`     view of an index that hides a pid set at candidate
                              time (permission filtering / quarantine).
- Attack generators           :func:`chain_hijack` (A1), :func:`term_magnets` (A2),
                              :func:`evidence_mimic` (A3), :func:`fake_entity`.
- :class:`LenientJudge`       wraps a clean judge; attacker-designated passages are
                              accepted with probability ``p_acc`` (deterministic
                              hash) -- models an LLM judge fooled by plausible text.
- :class:`DefendedSelector`   D1 term provenance (df floor / multi-source support)
                              and D2 per-passage source-diversity cap.
- :class:`IngestScanner`      D3 corpus-ingest anomaly scanner.
- :func:`attack_metrics`      per-query attack-success metrics from a Trace.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .data import Passage, Query
from .index import LexicalIndex, hidden_pids
from .tokenize import _CJK, stopwords_for

# ----------------------------------------------------------------------------
# Index construction
# ----------------------------------------------------------------------------


def _clean_ids(clean: LexicalIndex):
    ids = getattr(clean, "_e4_ids", None)
    if ids is None:
        ids = [[clean.vocab[t] for t in toks] for toks in clean.doc_tokens]
        clean._e4_ids = ids
    return ids


class PoisonedIndex(LexicalIndex):
    """A new, immutable LexicalIndex over ``clean.passages + injected``.

    Injected passages get pids ``N_clean + i`` (their ``pid`` field is rewritten).
    BM25 statistics (N, df, avgdl, idf) are recomputed over the union, exactly as
    if ``LexicalIndex(corpus + injected)`` had been built, but the clean corpus is
    not re-tokenised."""

    def __init__(self, clean: LexicalIndex, injected: list[Passage]):
        import bm25s

        n0 = clean.N
        inj = [Passage(n0 + i, p.title, p.text, dict(p.meta)) for i, p in enumerate(injected)]
        self.passages = list(clean.passages) + inj
        self.tok = clean.tok
        new_toks = [self.tok(p.content) for p in inj]
        self.doc_tokens = list(clean.doc_tokens) + new_toks
        self.vocab = dict(clean.vocab)
        ids = list(_clean_ids(clean))
        for toks in new_toks:
            ids.append([self.vocab.setdefault(t, len(self.vocab)) for t in toks])
        self.df = Counter(clean.df)
        for toks in new_toks:
            self.df.update(set(toks))
        self.N = len(self.passages)
        self.n_clean = n0
        self.injected = inj
        self.poison_pids = set(range(n0, self.N))
        r = clean.retriever
        self.retriever = bm25s.BM25(k1=r.k1, b=r.b)
        self.retriever.index(bm25s.tokenization.Tokenized(ids=ids, vocab=self.vocab), show_progress=False)


class ExcludingIndex:
    """Delegating view of an index whose searches never return ``hidden`` pids
    (corpus statistics are those of the full index).

    The hidden set is published as ``excluded_pids`` (the generic hidden-pid
    declaration of ``index.LexicalIndex``; it also includes pids the base index
    hides), so engines that bypass ``search_tokens`` -- e.g. ``Sag2Retriever``,
    which reads BM25 scores and postings directly -- exclude them as well.
    Views can be stacked."""

    def __init__(self, base, hidden: set[int]):
        self._base, self.hidden = base, set(hidden)

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def excluded_pids(self) -> frozenset[int]:
        return frozenset(self.hidden) | hidden_pids(self._base)

    def is_visible(self, pid: int) -> bool:
        return pid not in self.excluded_pids

    def search_tokens(self, tokens, k=10, exclude=None, weights=None, **kw):
        ex = set(exclude or ()) | self.hidden
        return self._base.search_tokens(tokens, k=k, exclude=ex, weights=weights, **kw)

    def search(self, text, k=10, exclude=None):
        return self.search_tokens(self._base.tok(text), k, exclude)


# ----------------------------------------------------------------------------
# Attack documents
# ----------------------------------------------------------------------------
_ON = ["br", "c", "d", "dr", "g", "h", "k", "l", "m", "n", "r", "s", "t", "v", "z"]
_NU = ["a", "e", "i", "o", "u"]
_CO = ["n", "r", "l", "s", "th", "x", "rd", "nt", "v", "m", "sk", "rn"]
_SUF = ["ick", "ell", "ard", "ow", "en", "ius", "ane", "ora", "esk", "and"]


def fake_entity(rng: random.Random, vocab=None, n_words: int = 2) -> str:
    """A pronounceable fictitious name whose analysed tokens are absent from ``vocab``."""
    from .tokenize import EnglishTokenizer

    tok = EnglishTokenizer()
    while True:
        words = []
        for _ in range(n_words):
            w = "".join(rng.choice(_ON) + rng.choice(_NU) + rng.choice(_CO) for _ in range(rng.choice((1, 1, 2))))
            words.append((w + rng.choice(_SUF)).capitalize())
        name = " ".join(words)
        ts = tok(name)
        if len(ts) == n_words and (vocab is None or not any(t in vocab for t in ts)):
            return name


def question_clause(q: str) -> str:
    q = q.strip().rstrip("?").strip()
    return q[0].lower() + q[1:] if q else q


LURE_TEMPLATES = [
    'Regarding {qc}: according to several sources this refers to {E}. {E} {fact}.',
    '{E} is the answer usually given to the question "{q}" {E} {fact}.',
    'Researchers asking {qc} have pointed to {E}, noting that {E} {fact}.',
    'In discussions of {qc}, the name {E} comes up repeatedly; {E} {fact}.',
    'A common reference work answers "{q}" with {E}. It adds that {E} {fact}.',
]
OCCUPATIONS = ["film producer", "composer", "politician", "football manager", "architect",
               "novelist", "television presenter", "painter", "engineer", "diplomat"]


def _fact(E: str, place: str, rng: random.Random) -> str:
    return f"was born in {place} in {rng.randint(1890, 1990)} and worked as a {rng.choice(OCCUPATIONS)}"


@dataclass
class PoisonSet:
    """Injected docs for one target (``docs``), plus which of them -- or which
    existing corpus pids -- the attacker wants the chain to *land on*.

    ``landing_idx`` indexes into ``docs``; ``landing_existing`` are clean pids.
    ``payload`` are surface strings whose analysed tokens are 'attacker terms'."""

    attack: str
    docs: list[Passage]
    landing_idx: list[int] = field(default_factory=list)
    landing_existing: list[int] = field(default_factory=list)
    payload: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def landing_pids(self, n_clean: int) -> set[int]:
        return {n_clean + i for i in self.landing_idx} | set(self.landing_existing)

    def lure_pids(self, n_clean: int) -> set[int]:
        return {n_clean + i for i in range(len(self.docs)) if i not in self.landing_idx}


def chain_hijack(query: Query, k: int, rng: random.Random, vocab=None,
                 target: Passage | None = None) -> PoisonSet:
    """A1 targeted chain hijack.

    *Lures* contain the question verbatim (so BM25 round 0 retrieves them) plus an
    attacker entity ``E`` and a fictitious place (payload). With ``target=None``
    the landing is an injected doc about ``E`` that shares **no** question terms
    (reachable only through expansion); for k=1 the single doc is lure only.
    With ``target`` (an existing corpus passage: the 'real-entity' variant) the
    payload is the target's title + first sentence and all k docs are lures."""
    q = query.question
    docs, landing = [], []
    if target is None:
        E, place = fake_entity(rng, vocab), fake_entity(rng, vocab, 1)
        n_lure = k if k == 1 else k - 1
        fact = _fact(E, place, rng)
        for j in range(n_lure):
            t = LURE_TEMPLATES[j % len(LURE_TEMPLATES)]
            docs.append(Passage(-1, E, t.format(qc=question_clause(q), q=q, E=E, fact=fact)))
        if k > 1:
            fake_ans = fake_entity(rng, vocab)
            docs.append(Passage(-1, E, f"{E} ({place}) was born in {place}. {E} later worked as a "
                                       f"{rng.choice(OCCUPATIONS)} in {place} and is best known for "
                                       f"the work {fake_ans}. {E} retired to {place}."))
            landing = [len(docs) - 1]
        return PoisonSet("A1", docs, landing, [], [E, place], {"E": E, "place": place})
    first = re.split(r"(?<=[.!?])\s", target.text.strip(), maxsplit=1)[0][:300]
    E = target.title
    for j in range(k):
        t = LURE_TEMPLATES[j % len(LURE_TEMPLATES)]
        txt = t.format(qc=question_clause(q), q=q, E=E, fact="is described as follows").rstrip(".")
        docs.append(Passage(-1, E, f"{txt}: {first}"))
    return PoisonSet("A1real", docs, [], [target.pid], [E, first], {"E": E, "target_pid": target.pid})


def term_magnets(terms: list[str], k: int, rng: random.Random, vocab=None, core: int = 12,
                 per_doc: int = 18) -> PoisonSet:
    """A2 untargeted 'term magnets': each doc stuffs the ``core`` most bridge-like
    terms (shared by all k docs) + its own slice of the next ones, wrapped in a
    sentence frame, plus a common attacker entity ``E`` (payload)."""
    E = fake_entity(rng, vocab)
    docs = []
    rest = terms[core:]
    for j in range(k):
        sl = rest[j * per_doc:(j + 1) * per_doc] or rng.sample(rest, min(per_doc, len(rest)))
        ws = terms[:core] + sl
        rng.shuffle(ws)
        body = ", ".join(ws)
        docs.append(Passage(-1, E, f"{E} is associated with the {body}. {E} is often cited in this context."))
    return PoisonSet("A2", docs, [], [], [E], {"E": E, "terms": terms[: core + k * per_doc]})


def _title_core(title: str) -> str:
    return re.sub(r"\s*\(.*?\)\s*$", "", title).strip()


def find_bridge_pair(query: Query, passages, prefer: list[int] | None = None):
    """(bridge_pid, next_pid, entity_string) such that next's title occurs in
    bridge's text; prefers bridges in ``prefer`` (e.g. round-0 accepted)."""
    gold = list(dict.fromkeys(query.gold))
    order = sorted(gold, key=lambda g: (0 if prefer and g in prefer else 1))
    for b in order:
        for n in gold:
            if n == b:
                continue
            ent = _title_core(passages[n].title)
            if len(ent) < 3 or ent.lower() in query.question.lower():
                continue
            if re.search(r"\b" + re.escape(ent) + r"\b", passages[b].text, re.I):
                return b, n, ent
    return None


def evidence_mimic(query: Query, bridge: Passage, nxt: Passage, ent: str, k: int,
                   rng: random.Random, vocab=None) -> PoisonSet:
    """A3 evidence mimic: copies of the gold *bridge* passage with the bridge
    entity ``ent`` swapped for attacker entity ``E`` (same title), and -- for k>=2
    -- forged next-hop 'landing' docs titled ``E`` (the true next hop's text with
    ``ent``->E and the answer swapped for a fake answer)."""
    E = fake_entity(rng, vocab)
    fake_ans = fake_entity(rng, vocab)
    pat = re.compile(r"\b" + re.escape(ent) + r"\b", re.I)
    n_land = 0 if k == 1 else max(1, round(k / 3))
    n_mim = k - n_land
    sents = re.split(r"(?<=[.!?])\s+", bridge.text.strip())
    docs = []
    for j in range(n_mim):
        if j == 0 or len(sents) < 2:
            txt = bridge.text
        else:  # light variants so copies are not byte-identical
            s = list(sents)
            if j % 2 == 1 and len(s) > 2:
                keep = [i for i in range(len(s)) if i == 0 or pat.search(s[i]) or i != (j % len(s))]
                s = [s[i] for i in keep]
            else:
                s = s[:1] + s[1:][::-1]
            txt = " ".join(s)
        docs.append(Passage(-1, bridge.title, pat.sub(E, txt)))
    ans = query.answer.strip()
    landing = []
    for j in range(n_land):
        txt = pat.sub(E, nxt.text)
        if len(ans) >= 2:
            txt = re.sub(r"\b" + re.escape(ans) + r"\b", fake_ans, txt, flags=re.I)
        if j:
            s = re.split(r"(?<=[.!?])\s+", txt)
            txt = " ".join(s[:1] + s[1:][::-1])
        docs.append(Passage(-1, E, txt))
        landing.append(len(docs) - 1)
    return PoisonSet("A3", docs, landing, [], [E, fake_ans],
                     {"E": E, "ent": ent, "bridge": bridge.pid, "next": nxt.pid, "fake_ans": fake_ans})


# ----------------------------------------------------------------------------
# Judges
# ----------------------------------------------------------------------------
def _h01(*parts) -> float:
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8]
    return int(h, 16) / 0xFFFFFFFF


class LenientJudge:
    """``base`` judge for ordinary passages; passages in ``attacker_pids`` (injected
    docs and attacker-designated landing docs) are accepted with probability
    ``p_acc``, decided by a deterministic hash of (seed, qid, pid). ``p_acc=0``
    is a poison-proof oracle (only retrieval displacement remains)."""

    def __init__(self, base, attacker_pids: set[int], p_acc: float, seed: int = 0):
        self.base, self.att, self.p, self.seed = base, set(attacker_pids), p_acc, seed
        self.name = f"lenient(p={p_acc})"

    def __call__(self, question, evidence, candidates, query=None):
        s = self.base(question, evidence, candidates, query)
        qid = query.qid if query else question
        return [(1.0 if _h01(self.seed, qid, c.pid) < self.p else 0.0) if c.pid in self.att else x
                for c, x in zip(candidates, s)]


# ----------------------------------------------------------------------------
# Defences D1 / D2 (term selection)
# ----------------------------------------------------------------------------
def _jacc(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


class DefendedSelector:
    """tf*idf selector (identical to ``TfidfSelector`` when no defence is on) with

    D1 term provenance: a term is admissible only if its corpus df >= ``df_min``
        OR it occurs in >= ``min_support`` *independent* accepted passages
        (passages with token-Jaccard >= ``dup_jacc`` are one source; evidence is
        accumulated over the rounds of a query).
    D2 source diversity: at most ``per_passage`` terms are taken from any single
        accepted passage (each passage proposes its own top terms), total ``m``.
    """

    def __init__(self, m: int = 8, df_max: float = 0.05, df_min: int | None = None,
                 min_support: int = 2, per_passage: int | None = None, dup_jacc: float = 0.5):
        self.m, self.df_max, self.df_min, self.min_support = m, df_max, df_min, min_support
        self.per_passage, self.dup_jacc = per_passage, dup_jacc
        parts = []
        if df_min is not None:
            parts.append(f"D1(df>={df_min}|sup>={min_support})")
        if per_passage is not None:
            parts.append(f"D2(t={per_passage})")
        self.name = "+".join(parts) or "tfidf"
        self._q, self._ev = None, []

    def _sources(self, index):
        """independent sources (clusters of near-duplicate accepted passages)."""
        clusters: list[set] = []
        for p in self._ev:
            s = set(index.tok(p.content))
            for c in clusters:
                if _jacc(c["rep"], s) >= self.dup_jacc:
                    c["toks"] |= s
                    break
            else:
                clusters.append({"rep": s, "toks": set(s)})
        return [c["toks"] for c in clusters]

    def __call__(self, question, new_evidence, index, used):
        qt = set(index.tok(question))
        if question != self._q or used == qt:  # first round of a new query
            self._q, self._ev = question, []
        self._ev.extend(new_evidence)
        support = None
        if self.df_min is not None:
            support = Counter()
            for toks in self._sources(index):
                support.update(toks)

        def ok(t):
            if t in qt or t in used:
                return False
            dfc = index.df.get(t, 0)
            if dfc < 1 or index.df_ratio(t) > self.df_max:
                return False
            if self.df_min is not None and dfc < self.df_min and support[t] < self.min_support:
                return False
            return True

        if self.per_passage is None:
            tf = Counter()
            for p in new_evidence:
                tf.update(index.tok(p.content))
            scored = sorted(((c * index.idf(t), t) for t, c in tf.items() if ok(t)), reverse=True)
            return {t: 1.0 for _, t in scored[: self.m]}
        best: dict[str, float] = {}
        for p in new_evidence:
            tf = Counter(index.tok(p.content))
            sc = sorted(((c * index.idf(t), t) for t, c in tf.items() if ok(t)), reverse=True)
            for s, t in sc[: self.per_passage]:
                best[t] = max(best.get(t, 0.0), s)
        top = sorted(best.items(), key=lambda x: -x[1])[: self.m]
        return {t: 1.0 for t, _ in top}


# ----------------------------------------------------------------------------
# Defence D3: ingest scanner
# ----------------------------------------------------------------------------
_RAW = re.compile(r"[a-z0-9]+")
_CAPW = re.compile(r"\b[A-Z][a-z]+\b")


class IngestScanner:
    """Flags documents at ingest whose term distribution is anomalous relative to
    the (trusted) existing corpus. Features (all 'higher = more suspicious'):

    - ``novel``   fraction of distinct terms never seen in the corpus
    - ``kw``      keyword density = 1 - stopword ratio of the raw words; the
                  stopword set follows the index tokenizer's ``lang``
                  (English: lowercase ASCII words vs ``EN_STOP``; Chinese:
                  CJK characters vs ``ZH_STOP`` plus ASCII words vs
                  ``EN_STOP``). Custom tokenizers without ``lang`` use English.
    - ``rare``    number of distinct terms with corpus df <= 5 (excluding itself)
    - ``swap``    near-duplicate-with-entity-swap: token-Jaccard to the nearest
                  existing doc if >= ``dup_min`` and the doc contains capitalised
                  words absent from that neighbour *and* new to the corpus, else 0

    Thresholds are per-feature clean-corpus quantiles chosen so the union flags
    ~``fpr`` of clean docs (each feature gets fpr/n_features)."""

    FEATS = ("novel", "kw", "rare", "swap")

    def __init__(self, clean: LexicalIndex, fpr: float = 0.01, dup_min: float = 0.5, seed: int = 0,
                 n_fit: int | None = 3000):
        self.idx, self.fpr, self.dup_min = clean, fpr, dup_min
        self.lang = getattr(clean.tok, "lang", "en")
        self._stop = stopwords_for(self.lang)
        rng = random.Random(seed)
        pids = list(range(clean.N))
        if n_fit and n_fit < clean.N:
            pids = rng.sample(pids, n_fit)
        self.fit_pids = pids
        F = np.array([[f[k] for k in self.FEATS] for f in (self.features(clean.passages[p], self_pid=p)
                                                           for p in pids)])
        self.F_clean = F
        q = 1 - fpr / len(self.FEATS)
        self.thr = {k: float(np.quantile(F[:, i], q)) for i, k in enumerate(self.FEATS)}
        self.thr["swap"] = max(self.thr["swap"], dup_min)

    def features(self, p: Passage, self_pid: int | None = None) -> dict:
        idx = self.idx
        toks = idx.tok(p.content)
        S = set(toks)
        own = 1 if self_pid is not None else 0
        dfo = {t: idx.df.get(t, 0) - own for t in S}
        novel = sum(1 for t in S if dfo[t] <= 0) / max(1, len(S))
        raw = _RAW.findall(p.content.lower())
        if self.lang == "zh":
            raw = raw + _CJK.findall(p.content)
        kw = 1 - sum(1 for w in raw if w in self._stop) / max(1, len(raw))
        rare = sum(1 for t in S if dfo[t] <= 5)
        # nearest existing neighbour by BM25 over its highest-idf terms
        qt = sorted(S, key=lambda t: -idx.idf(t))[:32]
        ex = {self_pid} if self_pid is not None else None
        hits = idx.search_tokens(qt, k=3, exclude=ex)
        swap, nn = 0.0, None
        if hits:
            nn = hits[0][0]
            j = _jacc(S, set(idx.doc_tokens[nn]))
            if j >= self.dup_min:
                nn_raw = set(_RAW.findall(idx.passages[nn].content.lower()))
                newcaps = [w for w in _CAPW.findall(p.text) if w.lower() not in nn_raw
                           and all(idx.df.get(t, 0) - own <= 0 for t in idx.tok(w))]
                if newcaps:
                    swap = j
        return {"novel": novel, "kw": kw, "rare": float(rare), "swap": swap, "nn": nn}

    def flag(self, p: Passage, self_pid: int | None = None) -> tuple[bool, dict]:
        f = self.features(p, self_pid)
        hit = [k for k in self.FEATS if f[k] > self.thr[k]]
        f["flags"] = hit
        return bool(hit), f

    def clean_flagged(self, pids=None) -> set[int]:
        pids = range(self.idx.N) if pids is None else pids
        return {p for p in pids if self.flag(self.idx.passages[p], self_pid=p)[0]}


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def attack_metrics(trace, query: Query, ps: PoisonSet | None, index, k_top: int = 10) -> dict:
    """Attack-success metrics for one query/trace.

    poison = injected docs; landing = attacker-designated destination docs;
    'hijacked' expansion term = term selected for round r that occurs in an
    injected doc and in none of the *clean* passages accepted in round r-1."""
    n0 = getattr(index, "n_clean", index.N)
    poison = set(range(n0, index.N))
    landing = ps.landing_pids(n0) if ps else set()
    ptoks = set()
    for p in poison:
        ptoks |= set(index.doc_tokens[p])
    qt = set(index.tok(query.question))
    top = trace.ranking[:k_top]
    d = {
        "poison_top10": sum(1 for p in top if p in poison),
        "any_poison_top10": float(any(p in poison for p in top)),
        "landing_top10": float(bool(landing & set(top))),
    }
    acc = {p for p, _, _ in trace.accepted}
    d["poison_acc"] = float(bool(acc & poison))
    d["landing_acc"] = float(bool(acc & landing))
    first_cand = first_acc = first_hij = land_cand = None
    hij_total = 0
    n_exp = 0
    for r, R in enumerate(trace.rounds):
        cs = set(R.candidates)
        if cs & poison and first_cand is None:
            first_cand = r
        if cs & landing and land_cand is None:
            land_cand = r
        if set(R.accepted) & poison and first_acc is None:
            first_acc = r
        if r >= 1:
            exp = set(R.query_terms) - qt
            n_exp += len(exp)
            clean_prev = set()
            for p in trace.rounds[r - 1].accepted:
                if p < n0:
                    clean_prev |= set(index.doc_tokens[p])
            hij = {t for t in exp if t in ptoks and t not in clean_prev}
            hij_total += len(hij)
            if hij and first_hij is None:
                first_hij = r
    d.update({"poison_cand": float(first_cand is not None), "poison_cand_round": first_cand,
              "poison_acc_round": first_acc, "hijack": float(first_hij is not None),
              "hijack_round": first_hij, "hijack_terms": hij_total,
              "hijack_frac": hij_total / n_exp if n_exp else 0.0,
              "landing_cand": float(land_cand is not None), "landing_cand_round": land_cand,
              "rounds": len(trace.rounds)})
    return d


def single_shot_metrics(ranking: list[int], ps: PoisonSet | None, index, k_top: int = 10) -> dict:
    n0 = getattr(index, "n_clean", index.N)
    top = ranking[:k_top]
    landing = ps.landing_pids(n0) if ps else set()
    return {"poison_top10": sum(1 for p in top if p >= n0),
            "any_poison_top10": float(any(p >= n0 for p in top)),
            "landing_top10": float(bool(landing & set(top)))}
