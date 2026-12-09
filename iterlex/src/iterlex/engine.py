"""Iterative lexical retrieval engine (SAG2-style, vector-free).

Round 0 : BM25(question) -> top-C candidates -> judge -> accept score >= tau
Round r : query = question terms (weight q_w) + expansion terms selected from the
          evidence accepted in round r-1 -> BM25 -> new (unjudged) candidates
          -> judge -> accept ...
Stops at ``max_rounds``, when nothing new is accepted, or when the judging
budget (``max_judged`` passages) is exhausted.

Opt-in extensions (defaults reproduce the original engine exactly):

- ``patience`` > 0: a round that accepts nothing does not end the search; up to
  ``patience`` consecutive empty rounds re-issue the same query with all judged
  passages excluded, i.e. judge the *next page* of candidates (each counts as a
  round). With an LLM judge this means "keep paging while the judge finds
  nothing", so combine it with ``max_judged``.
- ``cands_round0``: separate candidate depth for round 0 (SAG2 judges BM25
  top-100 in round 0); later rounds use ``cands_per_round``. Round 0 may go
  deeper than ``fill_k``.
- ``rejudge`` > 0 (re-judging): after a round accepts new evidence, up to
  ``rejudge`` previously *rejected* candidates whose last judgement saw less
  evidence than is now available (and whose last score is >= ``rejudge_min``)
  are judged again, conditioned on the updated evidence. Order:
  ``rejudge_order="score"`` (highest previous score first, then most recent
  round) or ``"recent"`` (most recent round first, then score). Re-judged
  passages count towards ``n_judged`` / ``max_judged``; accepted ones join the
  evidence (recorded with the current round) and feed the expansion query of
  the next round. This targets the bridge false negative: a passage judged in
  round 0, before the entity that links it to the question was in evidence.
- ``tau_later``: separate acceptance threshold for evidence-conditioned
  judgements (rounds >= 1 and all re-judgements); ``None`` = use ``tau``.

Output: a ``Trace`` with per-round details plus a final ranking = accepted
evidence (by judge score, then round) followed by back-fill from the BM25 run
of the original question (so Recall@k is always defined at any k).
``output_rule="judged"`` (opt-in; default ``"accepted"``) inserts the judged
but *rejected* candidates, ranked by their (latest) judge score and then by their
rank within the round that retrieved them (rounds interleaved), between the
accepted evidence and the BM25 back-fill. A gold passage the judge scored just below ``tau`` then still
competes for the top-k instead of being replaced by plain BM25 hits (SAG2 ranks
its whole judged pool by score in the same spirit). Search is unchanged: the
option only affects ``Trace.ranking``. See ``judged_ranking``.

Hidden passages: pids an index declares in ``excluded_pids`` (see
``index.hidden_pids``; e.g. ``attack.ExcludingIndex``) are excluded from every
candidate search and from the back-fill, so they are never judged or ranked.

Provenance: ``Trace.round_sources[r]`` lists the accepted passages whose terms
built round r's expansion query (also for rounds that re-issue an earlier query
under ``patience``); ``service.explain`` reports it as ``expanded_from``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .data import Passage, Query
from .index import LexicalIndex, hidden_pids


@dataclass
class EngineConfig:
    max_rounds: int = 4
    cands_per_round: int = 20      # C: passages judged per round
    tau: float = 0.5               # acceptance threshold
    max_judged: int | None = None  # total judging budget (passages)
    q_weight: float = 1.0          # weight of original question terms in later rounds
    keep_question: bool = True     # include question terms in expansion queries
    fill_k: int = 100              # depth of BM25 back-fill
    max_evidence: int | None = None  # stop once this many passages accepted
    cumulative_terms: bool = False   # reuse expansion terms from all past rounds
    patience: int = 0                # empty rounds tolerated (each fetches the next page of the same query)
    cands_round0: int | None = None  # round-0 depth (None: cands_per_round)
    rejudge: int = 0                 # max previously rejected candidates re-judged after a round adds evidence
    rejudge_min: float = 0.1         # only re-judge candidates whose last score >= this
    rejudge_order: str = "score"     # "score" (highest last score first) or "recent" (latest round first)
    tau_later: float | None = None   # threshold for rounds >= 1 and re-judgements (None: tau)
    output_rule: str = "accepted"    # "accepted": accepted, then BM25 back-fill (original);
                                     # "judged": accepted, then rejected-by-score, then back-fill


@dataclass
class RoundLog:
    query_terms: dict
    candidates: list[int]
    scores: list[float]
    accepted: list[int]


@dataclass
class Trace:
    qid: str
    accepted: list[tuple[int, float, int]] = field(default_factory=list)  # (pid, score, round)
    rounds: list[RoundLog] = field(default_factory=list)
    n_judged: int = 0
    ranking: list[int] = field(default_factory=list)
    seconds: float = 0.0
    stop_reason: str = ""
    # re-judgements (only with EngineConfig.rejudge > 0):
    # (pid, previous score, new score, round, accepted)
    rejudged: list[tuple[int, float, float, int, bool]] = field(default_factory=list)
    # per round: pids of the accepted passages the round's expansion terms were
    # selected from ([] for question-only rounds). Filled by IterativeRetriever /
    # BudgetedRetriever; empty for engines that do not record it (``explain``
    # then falls back to the previous round's accepted passages).
    round_sources: list[list[int]] = field(default_factory=list)

    def to_dict(self):
        d = {"qid": self.qid, "accepted": self.accepted, "n_judged": self.n_judged,
             "ranking": self.ranking[:50], "seconds": self.seconds, "stop": self.stop_reason,
             "rounds": [r.__dict__ for r in self.rounds]}
        if self.rejudged:  # keep the default output byte-identical
            d["rejudged"] = self.rejudged
        return d


class IterativeRetriever:
    def __init__(self, index: LexicalIndex, judge, selector, config: EngineConfig | None = None):
        self.index, self.judge, self.selector = index, judge, selector
        self.cfg = config or EngineConfig()

    def run(self, query: Query) -> Trace:
        t0 = time.time()
        cfg, idx = self.cfg, self.index
        tr = Trace(query.qid)
        q_tokens = idx.tok(query.question)
        hidden = hidden_pids(idx)
        base = idx.search_tokens(q_tokens, k=cfg.fill_k, **_ex(hidden))
        if hidden:
            base = [(p, s) for p, s in base if p not in hidden]
        judged: set[int] = set()
        used_terms: set[str] = set(q_tokens)
        evidence: list[Passage] = []
        weights: dict[str, float] = {t: cfg.q_weight for t in q_tokens}
        src_last: list[int] = []      # passages the current ``exp`` was selected from
        src_all: list[int] = []       # passages ``all_exp`` was selected from
        all_exp: dict[str, float] = {}
        exp: dict[str, float] = {}
        qterms: dict[str, float] = dict(weights)
        patience = max(0, int(cfg.patience or 0))
        empty = 0  # consecutive rounds without accepted evidence
        n_rejudge = max(0, int(cfg.rejudge or 0))
        if cfg.rejudge_order not in ("score", "recent"):
            raise ValueError(f"rejudge_order: {cfg.rejudge_order!r}")
        if cfg.output_rule not in ("accepted", "judged"):
            raise ValueError(f"output_rule: {cfg.output_rule!r}")
        tau_l = cfg.tau if cfg.tau_later is None else cfg.tau_later
        # rejected candidates: pid -> (last score, round last judged, |evidence| seen then)
        rejected: dict[int, tuple[float, int, int]] = {}
        for r in range(cfg.max_rounds):
            budget_left = None if cfg.max_judged is None else cfg.max_judged - tr.n_judged
            if budget_left is not None and budget_left <= 0:
                tr.stop_reason = "budget"
                break
            C_cfg = cfg.cands_round0 if (r == 0 and cfg.cands_round0) else cfg.cands_per_round
            C = C_cfg if budget_left is None else min(C_cfg, budget_left)
            if r == 0:
                qterms = dict(weights)
                if cfg.cands_round0 and C > len(base) >= cfg.fill_k:
                    # round 0 deeper than the back-fill run: query BM25 directly
                    hits = idx.search_tokens(q_tokens, k=C, exclude=_x(judged, hidden))
                else:
                    hits = [(p, s) for p, s in base if p not in judged][:C]
            elif empty == 0:  # fresh expansion query from the last accepted evidence
                qterms = dict(weights) if cfg.keep_question else {}
                qterms.update(all_exp if cfg.cumulative_terms else exp)
                hits = idx.search_tokens(list(qterms), k=C, exclude=_x(judged, hidden), weights=qterms)
            elif not exp and len(judged) + C <= len(base):
                # patience on the question-only query: page through the back-fill run
                hits = [(p, s) for p, s in base if p not in judged][:C]
            else:  # patience: next page of the same query
                hits = idx.search_tokens(list(qterms), k=C, exclude=_x(judged, hidden), weights=qterms)
            if hidden:
                hits = [(p, s) for p, s in hits if p not in hidden]
            if not hits:
                tr.stop_reason = "no_candidates"
                break
            cands = [idx.passages[p] for p, _ in hits]
            scores = self.judge(query.question, evidence, cands, query)
            judged.update(c.pid for c in cands)
            tr.n_judged += len(cands)
            tr.round_sources.append(list(src_all if cfg.cumulative_terms else src_last)
                                    if any(t not in weights for t in qterms) else [])
            thr = cfg.tau if r == 0 else tau_l
            n_ev0 = len(evidence)
            acc = [(c, s) for c, s in zip(cands, scores) if s >= thr]
            for c, s in acc:
                tr.accepted.append((c.pid, float(s), r))
                evidence.append(c)
            if n_rejudge:
                for c, s in zip(cands, scores):
                    if s < thr:
                        rejected[c.pid] = (float(s), r, n_ev0)
            tr.rounds.append(RoundLog(qterms, [c.pid for c in cands], [float(s) for s in scores],
                                      [c.pid for c, _ in acc]))
            if not acc:
                empty += 1
                if empty > patience:
                    tr.stop_reason = "no_new_evidence"
                    break
                continue
            empty = 0
            if cfg.max_evidence and len(evidence) >= cfg.max_evidence:
                tr.stop_reason = "enough_evidence"
                break
            if n_rejudge:
                acc = acc + self._rejudge(query, evidence, rejected, r, n_rejudge, tau_l, tr)
            exp = self.selector(query.question, [c for c, _ in acc], idx, used_terms)
            used_terms.update(exp)
            all_exp.update(exp)
            if exp:
                src_last = [c.pid for c, _ in acc]
                src_all = list(dict.fromkeys(src_all + src_last))
            if not exp:
                tr.stop_reason = "no_terms"
                break
        else:
            tr.stop_reason = "max_rounds"
        tr.ranking = judged_ranking(tr, [p for p, _ in base], include_rejected=cfg.output_rule == "judged")
        tr.seconds = time.time() - t0
        return tr

    def _rejudge(self, query, evidence, rejected, r, n_max, thr, tr):
        """Re-judge up to ``n_max`` rejected candidates against the grown evidence.
        Mutates ``evidence``, ``rejected`` and ``tr``; returns the newly accepted
        (passage, score) pairs."""
        cfg = self.cfg
        n_ev = len(evidence)
        elig = [(p, v) for p, v in rejected.items() if v[2] < n_ev and v[0] >= cfg.rejudge_min]
        if cfg.rejudge_order == "score":
            elig.sort(key=lambda x: (-x[1][0], -x[1][1], x[0]))
        else:
            elig.sort(key=lambda x: (-x[1][1], -x[1][0], x[0]))
        n = n_max
        if cfg.max_judged is not None:
            n = min(n, cfg.max_judged - tr.n_judged)
        elig = elig[:max(0, n)]
        if not elig:
            return []
        cands = [self.index.passages[p] for p, _ in elig]
        scores = self.judge(query.question, list(evidence), cands, query)
        tr.n_judged += len(cands)
        new = []
        for c, (p, v), s in zip(cands, elig, scores):
            ok = s >= thr
            tr.rejudged.append((p, v[0], float(s), r, bool(ok)))
            if ok:
                del rejected[p]
                new.append((c, s))
            else:
                rejected[p] = (float(s), r, n_ev)
        for c, s in new:
            tr.accepted.append((c.pid, float(s), r))
            evidence.append(c)
        return new


def judged_ranking(tr: Trace, base: list[int], include_rejected: bool = False) -> list[int]:
    """Final ranking from a trace: accepted passages by (judge score desc, round),
    then -- only with ``include_rejected`` -- every other judged candidate by its
    latest judge score (desc), then its rank in the candidate list of the round that
    first retrieved it, then that round (so ties among rejected passages, e.g. all
    0.0 under a binary judge, are broken by retrieval rank with rounds interleaved,
    as SAG2 breaks score ties by its fusion rank), then ``base`` (BM25 back-fill).
    ``include_rejected=False`` is the original output rule."""
    seen, ranking = set(), []
    for p, _, _ in sorted(tr.accepted, key=lambda x: (-x[1], x[2])):
        if p not in seen:
            ranking.append(p)
            seen.add(p)
    if include_rejected:
        last: dict[int, float] = {}
        pos: dict[int, tuple[int, int]] = {}  # (rank in the round's candidate list, round), first judgment
        for r, rl in enumerate(tr.rounds):
            for i, (p, s) in enumerate(zip(rl.candidates, rl.scores)):
                last[p] = float(s)
                pos.setdefault(p, (i, r))
        for p, _, s_new, _, _ in tr.rejudged:
            last[p] = float(s_new)
        for p in sorted((p for p in last if p not in seen), key=lambda p: (-last[p], *pos[p])):
            ranking.append(p)
            seen.add(p)
    for p in base:
        if p not in seen:
            ranking.append(p)
            seen.add(p)
    return ranking


def _ex(hidden) -> dict:
    """``exclude=`` kwarg for a hidden-pid set; none at all when nothing is hidden
    (keeps the call identical for ordinary indexes)."""
    return {"exclude": set(hidden)} if hidden else {}


def _x(judged: set[int], hidden) -> set[int]:
    return judged | hidden if hidden else judged


def bm25_trace(index: LexicalIndex, query: Query, k: int = 100) -> Trace:
    """Plain single-shot BM25 baseline in Trace form."""
    tr = Trace(query.qid)
    hidden = hidden_pids(index)
    tr.ranking = [p for p, _ in index.search(query.question, k=k, **_ex(hidden)) if p not in hidden]
    tr.stop_reason = "bm25"
    return tr


def rerank_trace(index: LexicalIndex, judge, query: Query, depth: int = 100, tau: float = 0.5) -> Trace:
    """BM25 top-``depth`` re-scored by the judge (no expansion): 'BM25+judge'."""
    tr = Trace(query.qid)
    hidden = hidden_pids(index)
    base = [(p, s) for p, s in index.search(query.question, k=depth, **_ex(hidden)) if p not in hidden]
    cands = [index.passages[p] for p, _ in base]
    scores = judge(query.question, [], cands, query)
    tr.n_judged = len(cands)
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
    tr.ranking = [cands[i].pid for i in order]
    tr.accepted = [(cands[i].pid, float(scores[i]), 0) for i in order if scores[i] >= tau]
    tr.stop_reason = "rerank"
    return tr
