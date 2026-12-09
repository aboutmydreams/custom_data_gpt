"""Budget-aware policies for the iterative retriever (E3).

- ``BudgetedRetriever``: the IterativeRetriever loop with pluggable stopping
  rules and a per-round candidate schedule. With ``stop="no_new"`` and no
  schedule it reproduces ``IterativeRetriever`` exactly.

  stop rules
    "no_new"      stop as soon as a round accepts nothing (engine default)
    "fixed"       always run ``max_rounds`` rounds (or until budget); an empty
                  round "pages" deeper with the previous query
    "patience"    tolerate ``patience`` consecutive empty rounds (paging deeper)
                  before stopping -- adaptive: spend more only while stuck early
    "oracle_hops" stop once |accepted| >= the query's gold hop count (upper
                  bound: uses the label n_hops), otherwise like "no_new"

  ``schedule``: list of per-round candidate counts C_r (last value repeats),
  e.g. [20, 10] = wide first round, narrow follow-ups.

  Like ``IterativeRetriever`` it never judges or ranks pids the index declares
  hidden (``excluded_pids``) and records ``Trace.round_sources``.

- ``CascadeJudge(cheap, expensive, lo, hi)``: the cheap judge screens every
  candidate; scores < lo are rejected, >= hi accepted, and only the borderline
  band [lo, hi) is sent to the expensive judge. Counts calls of each.
"""
from __future__ import annotations

import time

from .data import Passage, Query
from .engine import EngineConfig, IterativeRetriever, RoundLog, Trace, _ex, _x
from .index import hidden_pids


class BudgetedRetriever(IterativeRetriever):
    def __init__(self, index, judge, selector, config: EngineConfig | None = None, stop: str = "no_new",
                 patience: int = 1, schedule: list[int] | None = None):
        super().__init__(index, judge, selector, config)
        if stop not in ("no_new", "fixed", "patience", "oracle_hops"):
            raise ValueError(stop)
        self.stop, self.patience, self.schedule = stop, patience, schedule

    def _C(self, r: int) -> int:
        if not self.schedule:
            return self.cfg.cands_per_round
        return self.schedule[min(r, len(self.schedule) - 1)]

    def run(self, query: Query) -> Trace:
        t0 = time.time()
        cfg, idx = self.cfg, self.index
        tr = Trace(query.qid)
        q_tokens = idx.tok(query.question)
        hidden = hidden_pids(idx)
        base = idx.search_tokens(q_tokens, k=cfg.fill_k, **_ex(hidden))
        if hidden:
            base = [(p, s) for p, s in base if p not in hidden]
        src_last: list[int] = []
        src_all: list[int] = []
        judged: set[int] = set()
        used_terms: set[str] = set(q_tokens)
        evidence: list[Passage] = []
        weights = {t: cfg.q_weight for t in q_tokens}
        all_exp: dict[str, float] = {}
        exp: dict[str, float] = {}
        max_ev = query.n_hops if self.stop == "oracle_hops" else cfg.max_evidence
        empty_streak = 0
        for r in range(cfg.max_rounds):
            budget_left = None if cfg.max_judged is None else cfg.max_judged - tr.n_judged
            if budget_left is not None and budget_left <= 0:
                tr.stop_reason = "budget"
                break
            C = self._C(r) if budget_left is None else min(self._C(r), budget_left)
            if r == 0 or (not exp and not cfg.cumulative_terms):
                # round 0, or paging after an empty round 0: question-only BM25
                if r == 0:
                    hits = [(p, s) for p, s in base if p not in judged][:C]
                else:
                    hits = idx.search_tokens(list(weights), k=C, exclude=_x(judged, hidden), weights=weights)
                qterms = dict(weights)
            else:
                qterms = dict(weights) if cfg.keep_question else {}
                qterms.update(all_exp if cfg.cumulative_terms else exp)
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
            acc = [(c, s) for c, s in zip(cands, scores) if s >= cfg.tau]
            for c, s in acc:
                tr.accepted.append((c.pid, float(s), r))
                evidence.append(c)
            tr.rounds.append(RoundLog(qterms, [c.pid for c in cands], [float(s) for s in scores],
                                      [c.pid for c, _ in acc]))
            if not acc:
                empty_streak += 1
                if self.stop in ("no_new", "oracle_hops") or (self.stop == "patience" and empty_streak > self.patience):
                    tr.stop_reason = "no_new_evidence"
                    break
                continue  # page deeper with the same query (exp unchanged)
            empty_streak = 0
            if max_ev and len(evidence) >= max_ev:
                tr.stop_reason = "enough_evidence"
                break
            new_exp = self.selector(query.question, [c for c, _ in acc], idx, used_terms)
            used_terms.update(new_exp)
            all_exp.update(new_exp)
            if new_exp:
                src_last = [c.pid for c, _ in acc]
                src_all = list(dict.fromkeys(src_all + src_last))
            if not new_exp:
                if self.stop in ("no_new", "oracle_hops"):
                    tr.stop_reason = "no_terms"
                    break
                continue  # keep previous exp -> paging
            exp = new_exp
        else:
            tr.stop_reason = "max_rounds"
        acc_sorted = sorted(tr.accepted, key=lambda x: (-x[1], x[2]))
        seen, ranking = set(), []
        for p, _, _ in acc_sorted:
            if p not in seen:
                ranking.append(p)
                seen.add(p)
        for p, _ in base:
            if p not in seen:
                ranking.append(p)
                seen.add(p)
        tr.ranking = ranking
        tr.seconds = time.time() - t0
        return tr


class CascadeJudge:
    """Cheap judge screens; expensive judge only on cheap scores in [lo, hi)."""

    def __init__(self, cheap, expensive, lo: float, hi: float):
        self.cheap, self.expensive, self.lo, self.hi = cheap, expensive, lo, hi
        self.n_cheap = 0
        self.n_expensive = 0
        self.name = f"cascade({getattr(cheap, 'name', 'cheap')}->{getattr(expensive, 'name', 'exp')},{lo},{hi})"

    def reset(self):
        self.n_cheap = self.n_expensive = 0

    def __call__(self, question, evidence, candidates, query=None):
        cs = self.cheap(question, evidence, candidates, query)
        self.n_cheap += len(candidates)
        out = [1.0 if s >= self.hi else 0.0 for s in cs]
        border = [i for i, s in enumerate(cs) if self.lo <= s < self.hi]
        if border:
            es = self.expensive(question, evidence, [candidates[i] for i in border], query)
            self.n_expensive += len(border)
            for i, s in zip(border, es):
                out[i] = float(s)
        return out
