"""Prompt numbering: evidence [E1].. vs candidates [1].. (default), legacy [1].. for both.

The legacy prompt numbered evidence and candidates with the same [i] scheme, so a reply
{"2": 0.97} was ambiguous (candidate 2 or evidence 2?). These tests pin the fixed default,
the byte-identical legacy option, reply-key parsing, and cache-key separation.
"""
import hashlib
import json

import pytest

from iterlex.data import Passage, Query
from iterlex.judges import JUDGE_PROMPT, LLMJudge
from iterlex.llm_judges import (NECESSITY_PROMPT, NUMBERING_TAG, RELEVANCE_PROMPT, TrackedLLMJudge, _fmt,
                                build_prompt, cache_key, candidate_index, parse_scores)

EV = [Passage(90, "Flynn Rider", "voiced by Zachary Levi"), Passage(91, "Zachary Levi", "born in Lake Charles")]
CANDS = [Passage(i, f"T{i}", f"text {i}") for i in range(12)]
Q = Query("q", "Where was the voice of Flynn Rider born?", "", [91], 2)


def _legacy_fmt(ps, maxc):  # the original llm_judges/judges._fmt, verbatim
    return "\n".join(f"[{i+1}] {p.title}: {p.text[:maxc]}" for i, p in enumerate(ps)) or "(none)"


class Rec:
    """Fake JSON backend (TrackedLLMJudge interface) recording prompts."""

    def __init__(self, reply=None):
        self.prompts, self.reply = [], reply

    def __call__(self, prompt):
        self.prompts.append(prompt)
        n = sum(1 for line in prompt.split("Candidate passages:")[1].splitlines() if line.startswith("["))
        text = self.reply(n) if self.reply else json.dumps({str(i + 1): 0.1 * (i % 10) for i in range(n)})
        return {"text": text, "in_tok": 1, "out_tok": 1, "cost": 0.0, "api_ms": 1, "wall_s": 0.0}


def test_fixed_prompt_labels_evidence_distinctly():
    p = build_prompt(NECESSITY_PROMPT, Q.question, EV, CANDS[:3])
    ev_block = p.split("Evidence already collected (may be empty):")[1].split("Candidate passages:")[0]
    cand_block = p.split("Candidate passages:")[1]
    assert "[E1] Flynn Rider" in ev_block and "[E2] Zachary Levi" in ev_block
    assert "[1]" not in ev_block and "[2]" not in ev_block
    assert "[1] T0" in cand_block and "[3] T2" in cand_block and "[E" not in cand_block


def test_legacy_prompt_is_byte_identical_to_original():
    p = build_prompt(NECESSITY_PROMPT, Q.question, EV, CANDS[:3], legacy_numbering=True)
    orig = NECESSITY_PROMPT.format(question=Q.question, evidence=_legacy_fmt(EV, 600),
                                   candidates=_legacy_fmt(CANDS[:3], 600))
    assert p == orig
    assert cache_key(p, True, True) == hashlib.sha1(orig.encode()).hexdigest()


def test_no_evidence_prompts_identical_in_both_modes():
    a = build_prompt(NECESSITY_PROMPT, "q?", [], CANDS[:3])
    b = build_prompt(NECESSITY_PROMPT, "q?", [], CANDS[:3], legacy_numbering=True)
    assert a == b and "(none)" in a
    assert cache_key(a, False, False) == cache_key(b, True, False) == hashlib.sha1(a.encode()).hexdigest()
    # templates without an evidence slot are unaffected
    assert build_prompt(RELEVANCE_PROMPT, "q?", EV, CANDS[:2]) == \
        build_prompt(RELEVANCE_PROMPT, "q?", EV, CANDS[:2], legacy_numbering=True)


def test_fixed_cache_key_is_tagged():
    p = build_prompt(NECESSITY_PROMPT, Q.question, EV, CANDS[:3])
    assert cache_key(p, False, True) == hashlib.sha1((NUMBERING_TAG + p).encode()).hexdigest()
    assert cache_key(p, False, True) != hashlib.sha1(p.encode()).hexdigest()


@pytest.mark.parametrize("key,strict,exp", [
    ("1", True, 0), ("[3]", True, 2), ("C3", True, 2), ("cand 3", True, 2), ("candidate 10", True, 9),
    (" 2 ", True, 1), ("E1", True, None), ("[E2]", True, None), ("evidence 1", True, None), ("x", True, None),
    ("E2", False, 1), ("[E2]", False, 1), ("x", False, None),
])
def test_candidate_index(key, strict, exp):
    assert candidate_index(key, strict=strict) == exp


def test_parse_scores_strict_ignores_evidence_keys():
    text = '{"E1": 0.99, "E2": 0.97, "1": 0.2, "2": 0.05}'
    assert parse_scores(text, 2, strict_keys=True) == ([0.2, 0.05], 0)
    assert parse_scores('{"E2": 0.97}', 2, strict_keys=True) == ([0.0, 0.0], 2)   # no candidate key -> missing
    assert parse_scores('{"E2": 0.97}', 2, strict_keys=False) == ([0.0, 0.97], 1)  # legacy mapping
    assert LLMJudge.parse('{"E1": 0.9, "2": 0.4}', 2, strict_keys=True) == [0.0, 0.4]
    assert LLMJudge.parse('{"E1": 0.9, "2": 0.4}', 2) == [0.9, 0.4]


def test_tracked_judge_fixed_default_maps_scores_to_candidates(tmp_path):
    be = Rec()
    j = TrackedLLMJudge(be, NECESSITY_PROMPT, True, batch_size=10, cache_path=str(tmp_path / "c.jsonl"))
    s = j(Q.question, EV, CANDS, Q)
    assert len(s) == 12 and s[:3] == [0.0, 0.1, 0.2] and s[10:] == [0.0, 0.1]
    assert "[E1] Flynn Rider" in be.prompts[0] and "[E2] Zachary Levi" in be.prompts[0]
    # reloaded cache serves the same fixed prompts; legacy judge on the same file does NOT hit
    j2 = TrackedLLMJudge(be, NECESSITY_PROMPT, True, batch_size=10, cache_path=str(tmp_path / "c.jsonl"))
    assert j2(Q.question, EV, CANDS, Q) == s and j2.new_calls == 0
    jl = TrackedLLMJudge(be, NECESSITY_PROMPT, True, batch_size=10, cache_path=str(tmp_path / "c.jsonl"),
                         legacy_numbering=True)
    jl(Q.question, EV, CANDS, Q)
    assert jl.new_calls == 2 and "[1] Flynn Rider" in be.prompts[-1]


def test_fixed_judge_never_reuses_legacy_cache_with_evidence_but_shares_round0(tmp_path):
    legacy = str(tmp_path / "legacy.jsonl")
    be = Rec()
    jl = TrackedLLMJudge(be, NECESSITY_PROMPT, True, cache_path=legacy, legacy_numbering=True)
    jl(Q.question, [], CANDS[:10], Q)       # round-0 style (no evidence)
    jl(Q.question, EV, CANDS[:10], Q)       # later round (evidence)
    assert jl.new_calls == 2
    jf = TrackedLLMJudge(be, NECESSITY_PROMPT, True, cache_path=str(tmp_path / "fx.jsonl"), read_caches=[legacy])
    jf(Q.question, [], CANDS[:10], Q)
    assert jf.new_calls == 0                 # identical no-evidence prompt: shared
    jf(Q.question, EV, CANDS[:10], Q)
    assert jf.new_calls == 1                 # evidence prompt: fresh call under fixed numbering
    assert not open(legacy).read().count("\n") > 2  # read_caches are never written


def test_tracked_judge_evidence_only_reply_is_a_failure_in_fixed_mode():
    # a reply keyed only by evidence labels names no candidate -> unparseable -> retried, not cached
    be = Rec(reply=lambda n: json.dumps({"E1": 0.9, "E2": 0.9}))
    j = TrackedLLMJudge(be, NECESSITY_PROMPT, True, retries=1)
    s = j(Q.question, EV, CANDS[:4], Q)
    assert s == [0.0] * 4 and j.failures == 1 and j.attempts == 2 and j.new_calls == 0


def test_core_llmjudge_numbering(tmp_path):
    prompts = []

    def be(prompt):
        prompts.append(prompt)
        return '{"E1": 1.0, "1": 0.3, "2": 0.6}'

    j = LLMJudge(be, batch_size=10)
    assert j("Q?", EV, CANDS[:2], Q) == [0.3, 0.6]
    assert "[E1] Flynn Rider" in prompts[-1] and "[E2] Zachary Levi" in prompts[-1]
    jl = LLMJudge(be, batch_size=10, legacy_numbering=True)
    assert jl("Q?", EV, CANDS[:2], Q) == [0.3, 0.6]   # legacy: "E1" -> 1, then "1" overrides (dict order)
    assert prompts[-1] == JUDGE_PROMPT.format(question="Q?", evidence=_legacy_fmt(EV, 600),
                                              candidates=_legacy_fmt(CANDS[:2], 600))
    assert _fmt(EV, 600, "E").startswith("[E1] Flynn Rider")
