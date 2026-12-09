from iterlex.data import Query
from iterlex.engine import EngineConfig, IterativeRetriever, bm25_trace, rerank_trace
from iterlex.expand import DFBandSelector, EntitySelector, TfidfSelector, TitleSelector, UnionSelector
from iterlex.judges import OracleJudge


def const(v):
    return lambda q, e, c, query=None: [v] * len(c)


def fresh_terms(question, new_ev, index, used):
    """Always propose some unused vocabulary terms (keeps the loop going)."""
    out = {}
    for t in index.vocab:
        if t and t not in used:
            out[t] = 1.0
        if len(out) == 2:
            break
    return out


def run(index, q, judge, selector=None, **cfg):
    sel = selector or TfidfSelector(df_max=1.0, df_min_count=2)
    return IterativeRetriever(index, judge, sel, EngineConfig(**cfg)).run(q)


def test_two_hop_with_oracle(index, q1):
    tr = run(index, q1, OracleJudge(), cands_per_round=2)
    acc = [(p, r) for p, _, r in tr.accepted]
    assert (0, 0) in acc and (1, 1) in acc  # bridge passage found in round 1 via expansion
    assert tr.ranking[:2] == [0, 1]
    assert "zorblat" in tr.rounds[1].query_terms
    assert tr.stop_reason == "no_new_evidence"
    assert tr.n_judged == sum(len(r.candidates) for r in tr.rounds)
    assert len(set(tr.ranking)) == len(tr.ranking)


def test_bm25_alone_misses_bridge(index, q1):
    assert 1 not in bm25_trace(index, q1, k=2).ranking


def test_stop_no_new_evidence(index, q1):
    tr = run(index, q1, const(0.0))
    assert tr.stop_reason == "no_new_evidence" and len(tr.rounds) == 1 and tr.accepted == []
    assert tr.ranking  # back-fill from BM25


def test_stop_no_candidates(index):
    tr = run(index, Query("x", "qqqq zzzz", "", [], 1), const(1.0))
    assert tr.stop_reason == "no_candidates" and tr.rounds == [] and tr.ranking == []


def test_stop_max_rounds(index, q1):
    tr = run(index, q1, const(1.0), selector=fresh_terms, max_rounds=2, cands_per_round=1)
    assert tr.stop_reason == "max_rounds" and len(tr.rounds) == 2


def test_stop_budget(index, q1):
    tr = run(index, q1, const(1.0), selector=fresh_terms, cands_per_round=3, max_judged=5, max_rounds=10)
    assert tr.stop_reason == "budget" and tr.n_judged == 5
    assert [len(r.candidates) for r in tr.rounds][:2] == [3, 2]  # last round trimmed to the budget


def test_stop_enough_evidence(index, q1):
    tr = run(index, q1, const(1.0), cands_per_round=3, max_evidence=2)
    assert tr.stop_reason == "enough_evidence" and len(tr.accepted) == 3


def test_stop_no_terms(index, q1):
    tr = run(index, q1, OracleJudge(), selector=lambda *a: {})
    assert tr.stop_reason == "no_terms"


def test_tau_threshold(index, q1):
    assert run(index, q1, const(0.49), tau=0.5).accepted == []
    assert run(index, q1, const(0.5), tau=0.5, max_rounds=1).accepted


def test_judge_sees_accumulated_evidence(index, q1):
    seen = []

    def judge(question, evidence, cands, query=None):
        seen.append([p.pid for p in evidence])
        return OracleJudge()(question, evidence, cands, query)

    run(index, q1, judge, cands_per_round=2)
    assert seen[0] == [] and seen[1] == [0]


def test_trace_to_dict(index, q1):
    d = run(index, q1, OracleJudge(), cands_per_round=2).to_dict()
    assert d["stop"] and d["rounds"][0]["accepted"] == [0] and len(d["ranking"]) <= 50


def test_rerank_trace(index, q1):
    tr = rerank_trace(index, OracleJudge(), q1, depth=12)
    assert tr.n_judged > 0 and tr.stop_reason == "rerank"
    assert set(tr.ranking[: len(tr.accepted)]) == {p for p, _, _ in tr.accepted}


def test_selectors(index, passages):
    ev = [passages[0]]
    t = TfidfSelector(m=3, df_max=1.0)("Where was the director of Alpha Film born?", ev, index, set())
    assert len(t) <= 3 and "alpha" not in t
    assert "zorblat" in DFBandSelector(m=8, df_lo=2, df_hi_ratio=1.0)("q", ev, index, set())
    assert set(TitleSelector()("q", ev, index, {"alpha"})) == {"film"}
    ent = EntitySelector()("Alpha Film?", ev, index, set())
    assert "zorblat" in ent and "alpha" not in ent
    u = UnionSelector(TitleSelector(), EntitySelector(), m=3)
    assert len(u("q", ev, index, set())) == 3 and u.name == "title+entity"


def test_output_rule_judged_keeps_rejected_by_score(index, q1):
    """output_rule='judged': a judged-but-rejected passage is ranked by its judge
    score ahead of the BM25 back-fill; the default output and the search are unchanged."""
    def judge(question, evidence, cands, query=None):
        # accept passage 0 (round 0); the bridge passage 1 is scored just below tau
        return [1.0 if c.pid == 0 else (0.45 if c.pid == 1 else 0.05) for c in cands]

    kw = dict(cands_per_round=3, max_rounds=3)
    a = run(index, q1, judge, **kw)
    b = run(index, q1, judge, output_rule="judged", **kw)
    assert [r.candidates for r in a.rounds] == [r.candidates for r in b.rounds]
    assert a.accepted == b.accepted and a.n_judged == b.n_judged
    judged = [p for r in a.rounds for p in r.candidates]
    assert 1 in judged and b.ranking[:2] == [0, 1]
    # default: rejected passage 1 only appears via BM25 back-fill (if at all)
    assert a.ranking[0] == 0 and 1 not in a.ranking[:2]
    # all judged passages precede the back-fill, sorted by score then first-judged order
    assert set(b.ranking[:len(judged)]) == set(judged)
    assert len(set(b.ranking)) == len(b.ranking) and set(a.ranking) <= set(b.ranking) | set(judged)


def test_output_rule_invalid(index, q1):
    import pytest
    with pytest.raises(ValueError):
        run(index, q1, OracleJudge(), output_rule="bogus")
