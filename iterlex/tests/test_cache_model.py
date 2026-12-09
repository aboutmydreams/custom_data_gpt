"""Model in the LLM-judge cache key (llm_judges module docstring, 'Model in the cache key').

New entries are keyed in a model namespace and record the model; legacy (prompt-only) keys are
still served, but only from cache files whose recorded / file-name model matches the judge's.
"""
import hashlib
import json

import pytest

from iterlex.data import Passage, Query
from iterlex.judges import LLMJudge
from iterlex.llm_judges import (NECESSITY_PROMPT, CacheModelMismatch, TrackedLLMJudge, build_prompt,
                                cache_file_model, cache_key, model_family)

EV = [Passage(90, "Flynn Rider", "voiced by Zachary Levi")]
CANDS = [Passage(i, f"T{i}", f"text {i}") for i in range(3)]
Q = Query("q", "Where was the voice of Flynn Rider born?", "", [91], 2)


class Be:
    """Fake TrackedLLMJudge backend with a ``.model`` attribute."""

    def __init__(self, model, score=0.7):
        self.model, self.score, self.n = model, score, 0

    def __call__(self, prompt):
        self.n += 1
        return {"text": json.dumps({str(i + 1): self.score for i in range(3)}), "in_tok": 1, "out_tok": 1,
                "cost": 0.0, "api_ms": 1, "wall_s": 0.0}


def _legacy_line(path, prompt, score, legacy=True, has_ev=True):
    k = cache_key(prompt, legacy, has_ev)
    assert k == hashlib.sha1(prompt.encode()).hexdigest()  # legacy key = SHA-1 of the prompt
    rec = {"scores": [score] * 3, "raw": "", "meta": {"in_tok": 1, "out_tok": 1, "cost": 0, "api_ms": 1, "wall_s": 0}}
    with open(path, "a") as f:
        f.write(json.dumps({"k": k, "v": rec}) + "\n")


def test_key_namespaced_by_model():
    p = "some prompt"
    assert cache_key(p, True, False) == hashlib.sha1(p.encode()).hexdigest()
    assert cache_key(p, True, False, "haiku") == hashlib.sha1(b"model=haiku|some prompt").hexdigest()
    assert cache_key(p, True, False, "haiku") != cache_key(p, True, False, "sonnet")
    assert model_family("claude-haiku-5-5") == model_family("haiku") == "haiku"
    assert cache_file_model("/x/cache_sonnet_nec_fx_r5.jsonl") == "sonnet"
    assert cache_file_model("/x/cache_haiku_relevance.jsonl") == "haiku"
    assert cache_file_model("/x/judge.jsonl") is None


def test_legacy_entries_replay_and_new_entries_are_namespaced(tmp_path):
    path = str(tmp_path / "cache_haiku_necessity.jsonl")
    old = build_prompt(NECESSITY_PROMPT, Q.question, EV, CANDS, 600, True)
    _legacy_line(path, old, 0.9)
    be = Be("haiku")
    j = TrackedLLMJudge(be, NECESSITY_PROMPT, True, cache_path=path, legacy_numbering=True)
    assert j.model == "haiku"
    assert j(Q.question, EV, CANDS, Q) == [0.9] * 3 and be.n == 0  # legacy key still served
    assert j(Q.question, [], CANDS, Q) == [0.7] * 3 and be.n == 1  # new prompt -> new call
    last = json.loads(open(path).read().splitlines()[-1])
    newp = build_prompt(NECESSITY_PROMPT, Q.question, [], CANDS, 600, True)
    assert last["model"] == "haiku" and last["k"] == cache_key(newp, True, False, "haiku")
    # replay from the file: both entries hit, no call
    be2 = Be("haiku")
    j2 = TrackedLLMJudge(be2, NECESSITY_PROMPT, True, cache_path=path, legacy_numbering=True)
    assert j2(Q.question, EV, CANDS, Q) == [0.9] * 3 and j2(Q.question, [], CANDS, Q) == [0.7] * 3 and be2.n == 0
    assert j2.lookup(newp, False) is not None


def test_other_model_cannot_read_cache(tmp_path):
    path = str(tmp_path / "cache_haiku_necessity.jsonl")
    _legacy_line(path, build_prompt(NECESSITY_PROMPT, Q.question, EV, CANDS, 600, True), 0.9)
    with pytest.raises(CacheModelMismatch):  # file name says haiku
        TrackedLLMJudge(Be("sonnet"), NECESSITY_PROMPT, True, cache_path=path, legacy_numbering=True)
    with pytest.raises(CacheModelMismatch):  # also as a read-only cache
        TrackedLLMJudge(Be("sonnet"), NECESSITY_PROMPT, True, read_caches=[path],
                        cache_path=str(tmp_path / "cache_sonnet_x.jsonl"), legacy_numbering=True)
    # a file without a model in its name: per-line model records are checked
    neutral = str(tmp_path / "judge_cache.jsonl")
    TrackedLLMJudge(Be("haiku"), NECESSITY_PROMPT, False, cache_path=neutral, legacy_numbering=True)(Q.question, [], CANDS, Q)
    with pytest.raises(CacheModelMismatch):
        TrackedLLMJudge(Be("sonnet"), NECESSITY_PROMPT, False, cache_path=neutral, legacy_numbering=True)
    # same prompt, two models, one neutral file: namespaced keys keep them apart
    j = TrackedLLMJudge(Be("claude-haiku-5-5", 0.2), NECESSITY_PROMPT, False, cache_path=neutral, legacy_numbering=True)
    # same family (loads without error), but the namespace uses the exact model name -> new call
    assert j(Q.question, [], CANDS, Q) == [0.2] * 3 and j.backend.n == 1


def test_unknown_model_keeps_legacy_behaviour(tmp_path):
    path = str(tmp_path / "cache_sonnet_necessity.jsonl")

    def be(prompt):  # no .model attribute
        return {"text": '{"1": 0.5, "2": 0.5, "3": 0.5}', "in_tok": 1, "out_tok": 1, "cost": 0, "api_ms": 1, "wall_s": 0}
    j = TrackedLLMJudge(be, NECESSITY_PROMPT, False, cache_path=path, legacy_numbering=True)
    assert j.model is None
    j(Q.question, [], CANDS, Q)
    d = json.loads(open(path).read())
    assert "model" not in d and d["k"] == cache_key(build_prompt(NECESSITY_PROMPT, Q.question, [], CANDS, 600, True), True, False)


def test_core_llmjudge_model_key(tmp_path):
    path = str(tmp_path / "cache_haiku_core.jsonl")
    calls = []

    def be(prompt):
        calls.append(prompt)
        return '{"1": 0.8, "2": 0.1, "3": 0.1}'
    be.model = "haiku"
    j = LLMJudge(be, cache_path=path)
    assert j(Q.question, EV, CANDS) == [0.8, 0.1, 0.1] and len(calls) == 1
    d = json.loads(open(path).read())
    assert d["model"] == "haiku" and d["k"] == cache_key(calls[0], False, True, "haiku")
    assert LLMJudge(be, cache_path=path)(Q.question, EV, CANDS) == [0.8, 0.1, 0.1] and len(calls) == 1

    def be2(prompt):
        return "{}"
    be2.model = "sonnet"
    with pytest.raises(CacheModelMismatch):
        LLMJudge(be2, cache_path=path)
