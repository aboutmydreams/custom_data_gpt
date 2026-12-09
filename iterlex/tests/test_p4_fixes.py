"""Regression tests for fixed defects (see CHANGELOG 0.1.0, "Fixed"):
hidden-pid filtering in every engine, provenance of re-used expansion terms,
the custom-corpus schema of ``eval``, LLMJudge parse failures, and the
language-aware stopword feature of ``IngestScanner``."""
import json
import os
import subprocess

import pytest
from conftest import ZH_DEMO

from iterlex.attack import ExcludingIndex, IngestScanner
from iterlex.budget import BudgetedRetriever
from iterlex.data import Passage, load_jsonl
from iterlex.engine import EngineConfig, IterativeRetriever, bm25_trace, rerank_trace
from iterlex.expand import TfidfSelector
from iterlex.index import LexicalIndex, hidden_pids
from iterlex.judges import LLMJudge, OracleJudge
from iterlex.sag2_like import Sag2Config, Sag2Retriever
from iterlex.service import Pipeline, explain, load_corpus
from iterlex.tokenize import EN_STOP, ZH_STOP, get_tokenizer, stopwords_for


def const(v):
    return lambda q, e, c, query=None: [v] * len(c)


def sel():
    return TfidfSelector(df_max=1.0, df_min_count=2)


# ---------------------------------------------------------------- 1. hidden pids
ENGINES = {
    "iter": lambda ix, j: IterativeRetriever(ix, j, sel(), EngineConfig(cands_per_round=2)),
    "iter_patience_deep": lambda ix, j: IterativeRetriever(
        ix, j, sel(), EngineConfig(cands_per_round=2, patience=3, cands_round0=4, fill_k=2, rejudge=2)),
    "iter_cumulative": lambda ix, j: IterativeRetriever(
        ix, j, sel(), EngineConfig(cands_per_round=3, cumulative_terms=True, max_rounds=6)),
    "budget_fixed": lambda ix, j: BudgetedRetriever(ix, j, sel(), EngineConfig(cands_per_round=2), stop="fixed"),
    "budget_patience": lambda ix, j: BudgetedRetriever(ix, j, sel(), EngineConfig(cands_per_round=2),
                                                       stop="patience", patience=2),
    "sag2": lambda ix, j: Sag2Retriever(ix, j),
    "sag2_small_dpp": lambda ix, j: Sag2Retriever(ix, j, Sag2Config(candidate_k=4, seed_k=2, dpp=True)),
    "bm25": lambda ix, j: type("B", (), {"run": lambda self, q: bm25_trace(ix, q)})(),
    "rerank": lambda ix, j: type("R", (), {"run": lambda self, q: rerank_trace(ix, j, q)})(),
}


class DeclaringView:
    """A third-party index wrapper that only *declares* hidden pids: its
    searches do not filter, so engines must honour ``excluded_pids`` themselves."""

    def __init__(self, base, hidden):
        self._base, self.excluded_pids = base, frozenset(hidden)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _views(index, passages, hidden):
    own = LexicalIndex(passages, lang="en")
    own.excluded_pids = frozenset(hidden)
    return {"excluding": ExcludingIndex(index, hidden), "declaring": DeclaringView(index, hidden),
            "attribute": own, "stacked": ExcludingIndex(ExcludingIndex(index, {min(hidden)}), hidden)}


@pytest.mark.parametrize("engine", sorted(ENGINES))
@pytest.mark.parametrize("judge", ["oracle", "accept_all"])
def test_hidden_pids_never_candidates_nor_ranked(index, passages, q1, engine, judge):
    hidden = {0, 1, 2}  # the gold chain of q1 plus the city passage
    j = OracleJudge() if judge == "oracle" else const(1.0)
    for name, view in _views(index, passages, hidden).items():
        tr = ENGINES[engine](view, j).run(q1)
        judged = {p for r in tr.rounds for p in r.candidates} | {x[0] for x in tr.rejudged}
        assert not hidden & judged, (engine, name)
        assert not hidden & set(tr.ranking), (engine, name)
        assert not hidden & {p for p, _, _ in tr.accepted}, (engine, name)
        if engine not in ("bm25",):
            assert tr.ranking, (engine, name)  # the rest of the corpus is still searched


@pytest.mark.parametrize("engine", sorted(ENGINES))
def test_empty_hidden_set_changes_nothing(index, q1, engine):
    for j in (OracleJudge(), const(1.0)):
        a = ENGINES[engine](index, j).run(q1)
        b = ENGINES[engine](ExcludingIndex(index, set()), j).run(q1)
        assert a.ranking == b.ranking and [r.__dict__ for r in a.rounds] == [r.__dict__ for r in b.rounds]


def test_sag2_hidden_regression(index, q1):
    """Regression: Sag2Retriever read BM25 scores directly and judged/returned
    passages hidden by ExcludingIndex."""
    tr = Sag2Retriever(ExcludingIndex(index, set(q1.gold)), OracleJudge()).run(q1)
    assert not set(q1.gold) & set(tr.ranking)
    assert not set(q1.gold) & {p for r in tr.rounds for p in r.candidates}
    s2 = Sag2Retriever(ExcludingIndex(index, {0}), OracleJudge())
    assert 0 not in s2._retrieve(index.tok("Alpha Film director"), set(), 10)


def test_hidden_pids_protocol(index, passages):
    assert hidden_pids(index) == frozenset() and hidden_pids(object()) == frozenset()
    assert LexicalIndex.excluded_pids == frozenset() and index.is_visible(0)
    ex = ExcludingIndex(index, {1})
    assert ex.excluded_pids == {1} and not ex.is_visible(1) and ex.is_visible(0)
    assert ExcludingIndex(ex, {2}).excluded_pids == {1, 2}
    own = LexicalIndex(passages, lang="en")
    own.excluded_pids = frozenset({0})
    assert not own.is_visible(0)
    assert 0 not in [p for p, _ in own.search("Alpha Film directed Zorblat Quenn", k=12)]
    assert 0 in [p for p, _ in index.search("Alpha Film directed Zorblat Quenn", k=12)]
    assert own.idf("zorblat") == index.idf("zorblat")  # statistics still cover hidden passages


# ---------------------------------------------------------------- 2. provenance
def _judge_round0_only():
    calls = []

    def judge(q, ev, cands, query=None):  # accept a1 in round 0, nothing afterwards
        calls.append(1)
        return [1.0 if (c.pid == 0 and len(calls) == 1) else 0.0 for c in cands]

    return judge


@pytest.mark.parametrize("kind", ["iter", "budget"])
def test_provenance_of_reused_terms_under_patience(index, q1, kind):
    j = _judge_round0_only()
    if kind == "iter":
        eng = IterativeRetriever(index, j, sel(), EngineConfig(cands_per_round=2, patience=1, max_rounds=10))
    else:
        eng = BudgetedRetriever(index, j, sel(), EngineConfig(cands_per_round=2, max_rounds=10),
                                stop="patience", patience=1)
    tr = eng.run(q1)
    assert len(tr.rounds) == 3 and tr.rounds[1].query_terms == tr.rounds[2].query_terms
    assert tr.round_sources == [[], [0], [0]]
    rounds = explain(index, q1.question, tr)["trace"]["rounds"]
    assert [r["expanded_from"] for r in rounds] == [[], ["a1"], ["a1"]]
    for r in rounds[1:]:
        assert r["expansion_terms"] and r["expanded_from"]


def test_provenance_default_matches_previous_round(index, q1):
    tr = IterativeRetriever(index, OracleJudge(), sel(), EngineConfig(cands_per_round=2)).run(q1)
    rounds = explain(index, q1.question, tr)["trace"]["rounds"]
    prev = [[]] + [[index.passages[p].meta["doc_id"] for p in tr.rounds[r - 1].accepted]
                   for r in range(1, len(tr.rounds))]
    assert [r["expanded_from"] for r in rounds] == prev
    assert "round_sources" not in tr.to_dict()


def test_provenance_cumulative_terms(index, q1):
    tr = IterativeRetriever(index, const(1.0), sel(),
                            EngineConfig(cands_per_round=1, cumulative_terms=True, max_rounds=3)).run(q1)
    acc = [r.accepted for r in tr.rounds]
    assert tr.round_sources[0] == [] and tr.round_sources[2] == acc[0] + acc[1]


def test_pipeline_balanced_provenance(corpus_files):
    pipe = Pipeline.from_jsonl(corpus_files[0], judge=lambda q, e, c, query=None: [
        1.0 if p.meta["doc_id"] == "a1" else 0.0 for p in c], preset="balanced",
        config={"cands_round0": 1, "cands_per_round": 1})
    res = pipe.search("Where was the director of Alpha Film born?")
    rounds = res["trace"]["rounds"]
    assert len(rounds) >= 3
    for r in rounds[1:]:
        if r["expansion_terms"]:
            assert r["expanded_from"] == ["a1"]


# ---------------------------------------------------------------- 3. eval corpus schema
def test_load_jsonl_accepts_load_corpus_schema(tmp_path):
    c, q = tmp_path / "c.jsonl", tmp_path / "q.jsonl"
    c.write_text('{"id": "x1", "title": "A", "contents": "alpha beta", "src": "w"}\n\n'
                 '{"id": "x2", "title": null, "body": "beta gamma"}\n'
                 '{"id": "x3", "paragraph_text": "gamma delta"}\n')
    q.write_text('{"id": "q", "question": "alpha?", "gold": ["x1", "x3"]}\n\n')
    ds = load_jsonl(str(c), str(q))
    assert [(p.pid, p.title, p.text) for p in ds.corpus] == [(0, "A", "alpha beta"), (1, "", "beta gamma"),
                                                             (2, "", "gamma delta")]
    assert ds.corpus[0].meta == {"src": "w"} and ds.queries[0].gold == [0, 2]
    assert [p.text for p in load_corpus(str(c))] == [p.text for p in ds.corpus]
    c.write_text('{"id": "x1", "title": "A"}\n')
    with pytest.raises(ValueError, match="no text field"):
        load_jsonl(str(c), str(q))


def test_cli_eval_custom_contents_field(py, cli_env, tmp_path):
    c, q = tmp_path / "c.jsonl", tmp_path / "q.jsonl"
    c.write_text('{"id": "x1", "title": "A", "contents": "alpha beta"}\n'
                 '{"id": "x2", "title": "B", "contents": "beta gamma"}\n')
    q.write_text('{"id": "q", "question": "alpha?", "gold": ["x1"]}\n')
    r = subprocess.run([py, "-m", "iterlex.cli", "eval", "--dataset", "custom", "--corpus", str(c),
                        "--queries", str(q), "--judge", "oracle", "--out", str(tmp_path / "o.jsonl")],
                       capture_output=True, text=True, env=cli_env)
    assert r.returncode == 0, r.stderr
    assert "AE@5" in r.stdout


# ---------------------------------------------------------------- 4. LLMJudge parse failures
CANDS = [Passage(i, f"T{i}", f"text {i}") for i in range(3)]


class ScriptedBackend:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0) if self.replies else '{"1": 0.7, "2": 0.2, "3": 0.9}'
        if isinstance(r, Exception):
            raise r
        return r


def test_llm_unparseable_output_is_retried(tmp_path):
    be = ScriptedBackend(["I think candidate 1 is relevant.", ""])
    j = LLMJudge(be, retries=2)
    assert j("Q", [], CANDS) == [0.7, 0.2, 0.9] and len(be.prompts) == 3 and j.calls == 1


@pytest.mark.parametrize("bad", ["", "no json at all", "{broken", "   "])
def test_llm_unparseable_output_not_cached(tmp_path, bad):
    path = str(tmp_path / "cache.jsonl")
    be = ScriptedBackend([bad] * 3)
    j = LLMJudge(be, retries=2, cache_path=path)
    assert j("Q", [], CANDS) == [0.0, 0.0, 0.0]
    assert len(be.prompts) == 3 and "unparseable" in j.last_error
    assert j.cache == {} and (not os.path.exists(path) or open(path).read() == "")
    assert j("Q", [], CANDS) == [0.7, 0.2, 0.9]  # asked again, now cached
    assert len(j.cache) == 1 and len(be.prompts) == 4
    j2 = LLMJudge(ScriptedBackend([]), cache_path=path)
    assert j2("Q", [], CANDS) == [0.7, 0.2, 0.9] and j2.backend.prompts == []


def test_llm_exception_then_garbage_then_ok():
    be = ScriptedBackend([RuntimeError("boom"), "garbage"])
    j = LLMJudge(be, retries=2)
    assert j("Q", [], CANDS) == [0.7, 0.2, 0.9] and len(be.prompts) == 3


def test_llm_parse_ok():
    assert LLMJudge.parse_ok('x {"1": 1} y') and LLMJudge.parse_ok("{}")
    assert not any(LLMJudge.parse_ok(t) for t in ("", None, "none", "{bad", "[1, 2]"))


# ---------------------------------------------------------------- 5. IngestScanner stopwords
def test_stopwords_for_lang():
    assert stopwords_for("en") is EN_STOP and stopwords_for(None) is EN_STOP
    assert ZH_STOP <= stopwords_for("zh") and EN_STOP <= stopwords_for("zh")
    assert get_tokenizer("en").lang == "en" and get_tokenizer("zh").lang == "zh"


def test_ingest_scanner_english_kw_unchanged(index, passages):
    import re

    sc = IngestScanner(index, n_fit=None)
    assert sc.lang == "en"
    for p in passages + [Passage(99, "X", "The of and Zorblat in the city")]:
        raw = re.findall(r"[a-z0-9]+", p.content.lower())
        assert sc.features(p)["kw"] == 1 - sum(w in EN_STOP for w in raw) / max(1, len(raw))


def test_ingest_scanner_chinese_kw():
    ps = [Passage(i, d.get("title", ""), d["text"])
          for i, d in enumerate(json.loads(x) for x in open(os.path.join(ZH_DEMO, "corpus.jsonl")))]
    from iterlex.service import build_index

    idx = build_index(ps, "zh", "bigram")
    sc = IngestScanner(idx, n_fit=None)
    assert sc.lang == "zh"
    prose = sc.features(Passage(0, "", "他是在北京出生的导演，也是一个作家。"))["kw"]
    keywords = sc.features(Passage(0, "", "导演电影北京作家奖项青石桥"))["kw"]
    assert keywords == 1.0 and 0.0 < prose < 1.0
    # with English stopwords only, Chinese text had no measurable stopword ratio
    assert sc.features(Passage(0, "", "的了是在和"))["kw"] == 0.0


def test_custom_tokenizer_scanner_defaults_to_english(passages):
    from iterlex.service import build_index

    idx = build_index(passages, "en", tokenizer=lambda s: s.lower().split())
    assert IngestScanner(idx, n_fit=None).lang == "en"
