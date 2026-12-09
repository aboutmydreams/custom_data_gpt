"""Re-judging (EngineConfig.rejudge) and the later-round threshold (tau_later)."""
import json

from iterlex.engine import EngineConfig, IterativeRetriever
from iterlex.expand import TfidfSelector
from iterlex.judges import OracleJudge


class BridgeBlindJudge:
    """Fake judge: passage 0 (first hop) always 0.9; passage 1 (the bridge) is
    0.3 until passage 0 is in evidence, then 0.8; everything else 0.0 except
    passage 7 ('Directors', a distractor) which gets ``distractor``."""

    def __init__(self, distractor=0.0):
        self.calls = []
        self.distractor = distractor

    def __call__(self, question, evidence, candidates, query=None):
        ev = {p.pid for p in evidence}
        self.calls.append(([c.pid for c in candidates], sorted(ev)))
        out = []
        for c in candidates:
            if c.pid == 0:
                out.append(0.9)
            elif c.pid == 1:
                out.append(0.8 if 0 in ev else 0.3)
            elif c.pid == 7:
                out.append(self.distractor)
            else:
                out.append(0.0)
        return out


SEL = TfidfSelector(df_max=1.0, df_min_count=2)


def run(index, q, judge, **cfg):
    return IterativeRetriever(index, judge, SEL, EngineConfig(**cfg)).run(q)


def test_default_has_no_rejudge(index, q1):
    j = BridgeBlindJudge()
    tr = run(index, q1, j, cands_per_round=12)
    # bridge judged in round 0 (all 12 passages are candidates), rejected, never re-judged
    assert 0 in [p for p, _, _ in tr.accepted] and 1 not in [p for p, _, _ in tr.accepted]
    assert tr.rejudged == [] and "rejudged" not in tr.to_dict()


def test_rejudge_recovers_bridge(index, q1):
    j = BridgeBlindJudge()
    tr = run(index, q1, j, cands_per_round=12, rejudge=5)
    acc = {p: r for p, _, r in tr.accepted}
    assert acc.get(1) == 0  # recovered in round 0's re-judge step
    assert any(p == 1 and old == 0.3 and new == 0.8 and ok for p, old, new, _, ok in tr.rejudged)
    # re-judged passages are counted as judged; the re-judge call saw the grown evidence
    assert tr.n_judged == sum(len(r.candidates) for r in tr.rounds) + len(tr.rejudged)
    assert j.calls[1] == ([1], [0])
    assert tr.ranking[:2] == [0, 1]
    assert "rejudged" in json.loads(json.dumps(tr.to_dict()))


def test_rejudge_min_filters(index, q1):
    tr = run(index, q1, BridgeBlindJudge(), cands_per_round=12, rejudge=5, rejudge_min=0.5)
    assert tr.rejudged == [] and 1 not in [p for p, _, _ in tr.accepted]


def test_rejudge_respects_cap_and_order(index, q1):
    j = BridgeBlindJudge(distractor=0.4)  # passage 7 outranks the bridge (0.3) by previous score
    tr = run(index, q1, j, cands_per_round=12, rejudge=1)
    assert [x[0] for x in tr.rejudged][:1] == [7]
    assert 1 not in [p for p, _, _ in tr.accepted]
    tr2 = run(index, q1, BridgeBlindJudge(distractor=0.4), cands_per_round=12, rejudge=2)
    assert {x[0] for x in tr2.rejudged} >= {1, 7} and 1 in [p for p, _, _ in tr2.accepted]


def test_rejudge_respects_budget(index, q1):
    n0 = len(run(index, q1, BridgeBlindJudge(), cands_per_round=12).rounds[0].candidates)
    tr = run(index, q1, BridgeBlindJudge(), cands_per_round=12, rejudge=5, max_judged=n0)
    assert tr.n_judged == n0 and tr.rejudged == []
    tr = run(index, q1, BridgeBlindJudge(), cands_per_round=12, rejudge=5, max_judged=n0 + 1)
    assert tr.n_judged <= n0 + 1 and len(tr.rejudged) == 1


def test_rejudge_only_when_evidence_grew(index, q1):
    # nothing accepted -> no evidence growth -> no re-judging, same stop as default
    tr = run(index, q1, lambda q, e, c, query=None: [0.2] * len(c), rejudge=10)
    assert tr.rejudged == [] and tr.stop_reason == "no_new_evidence" and len(tr.rounds) == 1


def test_rejudged_evidence_feeds_expansion(index, q1):
    # round 0 judges only the top-2; bridge-blind judge rejects the bridge if it is among them.
    tr = run(index, q1, BridgeBlindJudge(), cands_per_round=12, rejudge=5, max_rounds=2)
    if len(tr.rounds) > 1:
        # expansion query of round 1 contains terms of the re-judged bridge passage (Vexhollow)
        assert any("vexhollow" in t for t in tr.rounds[1].query_terms)


def test_tau_later(index, q1):
    # oracle scores are 0/1, so tau_later=1.0 still accepts gold; tau_later>1 rejects all later rounds
    a = run(index, q1, OracleJudge(), cands_per_round=2)
    b = run(index, q1, OracleJudge(), cands_per_round=2, tau_later=1.0)
    assert a.to_dict() | {"seconds": 0} == b.to_dict() | {"seconds": 0}
    c = run(index, q1, OracleJudge(), cands_per_round=2, tau_later=1.01)
    assert [r for _, _, r in c.accepted] == [0] and c.stop_reason == "no_new_evidence"


def test_tau_later_applies_to_rejudge(index, q1):
    tr = run(index, q1, BridgeBlindJudge(), cands_per_round=12, rejudge=5, tau_later=0.85)
    assert 1 not in [p for p, _, _ in tr.accepted]
    assert any(p == 1 and not ok for p, _, _, _, ok in tr.rejudged)


def test_defaults_identical_to_explicit_off(index, q1):
    for q in (q1,):
        a = run(index, q, OracleJudge(), cands_per_round=3).to_dict()
        b = run(index, q, OracleJudge(), cands_per_round=3, rejudge=0, tau_later=None).to_dict()
        a["seconds"] = b["seconds"] = 0
        assert a == b
