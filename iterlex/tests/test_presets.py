"""Opt-in engine extensions (patience, cands_round0), extra selectors, the
SAG2-like engine, presets and stable tie-breaking. Tiny corpus, no network."""
import json

import pytest

import iterlex as il
from iterlex.data import Passage
from iterlex.engine import EngineConfig, IterativeRetriever
from iterlex.expand import SELECTORS, TfidfSelector
from iterlex.expand_plus import EntityBandSelector
from iterlex.index import LexicalIndex
from iterlex.judges import OracleJudge
from iterlex.service import ALL_SELECTORS, PRESETS, Pipeline, make_selector

from test_cli import Q1, cli


def const(v):
    return lambda q, e, c, query=None: [v] * len(c)


def accept_only(*pids):
    return lambda q, e, c, query=None: [1.0 if p.pid in pids else 0.0 for p in c]


def sel():
    return TfidfSelector(df_max=1.0, df_min_count=2)


def eng(index, judge, selector=None, **cfg):
    return IterativeRetriever(index, judge, selector or sel(), EngineConfig(**cfg))


def snapshot(tr):
    return (tr.ranking, tr.accepted, tr.n_judged, tr.stop_reason,
            [(r.query_terms, r.candidates, r.scores, r.accepted) for r in tr.rounds])


# --------------------------------------------------------------------------- defaults unchanged
def test_new_fields_default_to_legacy_behaviour(index, q1):
    c = EngineConfig()
    assert c.patience == 0 and c.cands_round0 is None
    for judge in (OracleJudge(), const(0.0), const(1.0)):
        for kw in ({}, {"cands_per_round": 2}, {"cands_per_round": 3, "max_judged": 5}):
            a = eng(index, judge, **kw).run(q1)
            b = eng(index, judge, patience=0, cands_round0=None, **kw).run(q1)
            assert snapshot(a) == snapshot(b)


# --------------------------------------------------------------------------- patience
def test_patience_pages_question_query(index, q1):
    base = [p for p, _ in index.search_tokens(index.tok(q1.question), k=100)]
    tr = eng(index, const(0.0), cands_per_round=2, patience=2, max_rounds=10).run(q1)
    assert tr.stop_reason == "no_new_evidence" and len(tr.rounds) == 3 and tr.n_judged == 6
    assert [p for r in tr.rounds for p in r.candidates] == base[:6]  # consecutive pages, no overlap
    assert eng(index, const(0.0), cands_per_round=2).run(q1).n_judged == 2  # legacy: stop at once


def test_patience_finds_gold_beyond_first_page(index, q1):
    base = [p for p, _ in index.search_tokens(index.tok(q1.question), k=100)]
    target = base[3]
    j = accept_only(target)
    assert eng(index, j, cands_per_round=2).run(q1).accepted == []
    tr = eng(index, j, cands_per_round=2, patience=1).run(q1)
    assert (target, 1.0, 1) in tr.accepted and tr.ranking[0] == target


def test_patience_reissues_expansion_query(index, q1):
    calls = []

    def judge(q, ev, cands, query=None):  # accept a1 in round 0, nothing afterwards
        calls.append(len(calls))
        return [1.0 if (c.pid == 0 and len(calls) == 1) else 0.0 for c in cands]

    tr = eng(index, judge, cands_per_round=2, patience=1, max_rounds=10).run(q1)
    assert len(tr.rounds) == 3 and tr.stop_reason == "no_new_evidence"
    r1, r2 = tr.rounds[1], tr.rounds[2]
    assert r1.query_terms == r2.query_terms and "zorblat" in r1.query_terms  # same query, next page
    seen = [p for r in tr.rounds for p in r.candidates]
    assert len(seen) == len(set(seen))


def test_patience_respects_budget_and_max_rounds(index, q1):
    tr = eng(index, const(0.0), cands_per_round=2, patience=5, max_judged=5, max_rounds=10).run(q1)
    assert tr.stop_reason == "budget" and tr.n_judged == 5
    tr = eng(index, const(0.0), cands_per_round=1, patience=5, max_rounds=3).run(q1)
    assert tr.stop_reason == "max_rounds" and len(tr.rounds) == 3


# --------------------------------------------------------------------------- cands_round0
def test_cands_round0(index, q1):
    tr = eng(index, OracleJudge(), cands_per_round=2, cands_round0=5).run(q1)
    assert len(tr.rounds[0].candidates) == 5
    assert all(len(r.candidates) <= 2 for r in tr.rounds[1:])
    assert {0, 1} <= {p for p, _, _ in tr.accepted}


def test_cands_round0_deeper_than_fill_k(index, q1):
    n_pos = len(index.search_tokens(index.tok(q1.question), k=100))
    tr = eng(index, const(0.0), cands_per_round=2, cands_round0=n_pos, fill_k=3).run(q1)
    assert len(tr.rounds[0].candidates) == n_pos > 3
    assert len(tr.ranking) == 3  # back-fill depth still fill_k
    tr = eng(index, const(0.0), cands_per_round=n_pos, fill_k=3).run(q1)
    assert len(tr.rounds[0].candidates) == 3  # legacy: round 0 capped at fill_k


def test_cands_round0_budget(index, q1):
    tr = eng(index, const(0.0), cands_round0=8, max_judged=4).run(q1)
    assert tr.n_judged == 4 and len(tr.rounds[0].candidates) == 4


# --------------------------------------------------------------------------- selectors
def test_entband_selector(index, passages):
    s = EntityBandSelector(m=4, df_hi=1.0)
    t = s("Where was the director of Alpha Film born?", [passages[0]], index, set())
    assert "quenn" in t and "alpha" not in t and len(t) <= 4
    assert s("q", [passages[0]], index, set(t)).keys().isdisjoint(t)
    assert il.EntityBandSelector is EntityBandSelector and "entband" in il.PLUS_SELECTORS


def test_make_selector_plus_names(index):
    assert make_selector("entband", index, m=16).name == "entband"
    assert make_selector("entband", index, m=16).m == 16
    assert make_selector("linktfidf", index).name == "linktfidf"
    assert make_selector("bridge", index).name == "bridge"
    assert make_selector("entband+title", index).name == "entband+title"
    assert set(SELECTORS) == {"tfidf", "dfband", "title", "entity"}  # core registry unchanged
    assert {"entband", "linktfidf", "bridge"} <= set(ALL_SELECTORS)
    with pytest.raises(ValueError):
        make_selector("nope")


def test_entband_chain(index, q1):
    tr = eng(index, OracleJudge(), selector=EntityBandSelector(m=8, df_hi=1.0), cands_per_round=2).run(q1)
    assert {(0, 0), (1, 1)} <= {(p, r) for p, _, r in tr.accepted}


# --------------------------------------------------------------------------- SAG2-like engine
def test_sag2_engine(index, q1):
    tr = il.Sag2Retriever(index, OracleJudge(), il.Sag2Config()).run(q1)
    assert set(tr.ranking[:2]) == {0, 1} and tr.n_judged > 0
    tr = il.Sag2Retriever(index, const(0.0), il.Sag2Config(max_hops=1)).run(q1)
    assert tr.accepted == [] and len(tr.rounds) <= 2


def test_pipeline_engine_sag2(corpus_files):
    pipe = Pipeline.from_jsonl(corpus_files[0], judge="oracle", engine="sag2", sag2_config={"max_hops": 1})
    assert isinstance(pipe.engine, il.Sag2Retriever) and pipe.engine.cfg.max_hops == 1
    res = pipe.search(Q1, k=5, gold=["a1", "a2"])
    assert {e["doc_id"] for e in res["evidence"]} == {"a1", "a2"}
    json.dumps(res)
    with pytest.raises(ValueError):
        Pipeline.from_jsonl(corpus_files[0], judge="oracle", engine="nope")


# --------------------------------------------------------------------------- presets
def test_pipeline_default_unchanged(corpus_files):
    pipe = Pipeline.from_jsonl(corpus_files[0], judge="oracle")
    assert pipe.engine_kind == "iter" and type(pipe.engine) is IterativeRetriever
    assert pipe.selector.name == "tfidf" and pipe.config == EngineConfig()


def test_presets(corpus_files):
    assert set(PRESETS) == {"fast", "balanced", "sag2"}
    fast = Pipeline.from_jsonl(corpus_files[0], judge="oracle", preset="fast")
    assert fast.selector.name == "entband" and fast.selector.m == 16
    assert fast.config.cands_per_round == 20 and fast.config.patience == 0
    bal = Pipeline.from_jsonl(corpus_files[0], judge="oracle", preset="balanced")
    assert bal.selector.m == 20 and bal.config.cands_round0 == 100
    assert bal.config.cands_per_round == 50 and bal.config.patience == 2
    s2 = Pipeline.from_preset(fast.index, "sag2", judge="oracle")
    assert isinstance(s2.engine, il.Sag2Retriever)
    for p in (fast, bal, s2):
        res = p.search(Q1, k=5, gold=["a1", "a2"])
        assert {e["doc_id"] for e in res["evidence"]} == {"a1", "a2"}


def test_preset_overrides(corpus_files):
    p = Pipeline.from_jsonl(corpus_files[0], judge="oracle", preset="balanced", selector="title",
                            config={"cands_per_round": 5}, selector_kwargs={"m": 3})
    assert p.selector.name == "title" and p.selector.m == 3
    assert p.config.cands_per_round == 5 and p.config.cands_round0 == 100
    with pytest.raises(ValueError):
        Pipeline.from_jsonl(corpus_files[0], preset="nope")


# --------------------------------------------------------------------------- CLI
def test_cli_preset_engine_selector(py, cli_env, corpus_files):
    run = lambda *a: json.loads(cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1,  # noqa: E731
                                    "--judge", "oracle", "--gold", "a1,a2", "--json", *a).stdout)
    for args in (("--preset", "fast"), ("--preset", "balanced", "--C", "2"), ("--preset", "sag2"),
                 ("--engine", "sag2"), ("--selector", "entband", "--C", "2"),
                 ("--patience", "1", "--C0", "4", "--C", "2")):
        res = run(*args)
        assert {e["doc_id"] for e in res["evidence"]} == {"a1", "a2"}, args
    res = run("--patience", "1", "--C0", "4", "--C", "2")
    assert len(res["trace"]["rounds"][0]["candidates"]) == 4
    assert "--preset" in cli(py, cli_env, "search", "--help").stdout


def test_cli_eval_preset(py, cli_env, corpus_files, tmp_path):
    out = str(tmp_path / "run.jsonl")
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "oracle", "--preset", "sag2", "--out", out)
    assert "method=sag2" in r.stdout and "AE@5" in r.stdout


# --------------------------------------------------------------------------- stable ties
def _dup_index(**kw):
    texts = ["red apple pie", "green tree", "red apple pie", "red apple pie", "blue sky", "red apple pie"]
    return LexicalIndex([Passage(i, "", t) for i, t in enumerate(texts)], **kw)


def test_stable_ties_prefix_and_pid_order():
    idx = _dup_index(stable_ties=True)
    full = idx.search("red apple", k=10)
    assert [p for p, _ in full] == [0, 2, 3, 5]
    for k in range(1, 5):
        assert idx.search("red apple", k=k) == full[:k]
    assert [p for p, _ in idx.search_tokens(idx.tok("red apple"), k=2, exclude={0})] == [2, 3]


def test_stable_ties_default_off_and_per_call():
    idx = _dup_index()
    assert idx.stable_ties is False and LexicalIndex.stable_ties is False
    assert [p for p, _ in idx.search_tokens(idx.tok("red apple"), k=3, stable_ties=True)] == [0, 2, 3]
    assert {p for p, _ in idx.search("red apple", k=10)} == {0, 2, 3, 5}
