import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from iterlex.data import Passage, Query
from iterlex.judges import (LexicalRelevanceJudge, LLMJudge, MixtureJudge, NoisyOracleJudge, OracleJudge,
                            openai_compatible_backend)
from iterlex.service import make_judge

CANDS = [Passage(i, f"T{i}", f"text {i}") for i in range(25)]
Q = Query("q", "question?", "", [1, 3], 2)


def test_oracle():
    assert OracleJudge()("q", [], CANDS[:4], Q) == [0, 1, 0, 1]
    assert OracleJudge()("q", [], CANDS[:2], None) == [0, 0]


def test_noisy_oracle_rates_and_determinism():
    gold_all = Query("q", "x", "", list(range(1000)), 1)
    cands = [Passage(i, "", "") for i in range(1000)]
    s = NoisyOracleJudge(fn=0.3, seed=1)("x", [], cands, gold_all)
    assert 0.25 < 1 - sum(s) / 1000 < 0.35
    s_fp = NoisyOracleJudge(fp=0.2)("x", [], cands, Query("q", "x", "", [], 1))
    assert 0.15 < sum(s_fp) / 1000 < 0.25
    assert NoisyOracleJudge(fp=0.2)("x", [], cands, Query("q", "x", "", [], 1)) == s_fp
    s_sig = NoisyOracleJudge(sigma=0.3)("x", [], cands[:50], gold_all)
    assert all(0 <= v <= 1 for v in s_sig) and len(set(s_sig)) > 1


def test_noisy_zero_noise_equals_oracle():
    assert NoisyOracleJudge()("q", [], CANDS[:5], Q) == OracleJudge()("q", [], CANDS[:5], Q)


def test_lexrel():
    j = LexicalRelevanceJudge()
    c = [Passage(0, "Oslo", "capital of Norway"), Passage(1, "", "unrelated words")]
    s = j("Is Oslo the capital of Norway?", [], c)
    assert s[0] == 1.0 and s[1] == 0.0
    assert j("the of", [], c) == [0.0, 0.0]  # only stopwords


def test_mixture_extremes():
    a, b = OracleJudge(), (lambda q, e, c, query=None: [0.5] * len(c))
    assert MixtureJudge(a, b, 1.0)("q", [], CANDS[:4], Q) == [0, 1, 0, 1]
    assert MixtureJudge(a, b, 0.0)("q", [], CANDS[:4], Q) == [0.5] * 4


class FakeBackend:
    """Returns a score of 0.9 for even-numbered candidates in each batch."""

    def __init__(self, fail=0, text=None):
        self.prompts, self.fail, self.text = [], fail, text

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.fail > 0:
            self.fail -= 1
            raise RuntimeError("boom")
        if self.text is not None:
            return self.text
        n = prompt.split("Candidate passages:")[1].count("\n[")
        n += 1  # first candidate line has no preceding "\n[" after the header newline
        return "sure: " + json.dumps({str(i + 1): (0.9 if i % 2 == 0 else 0.1) for i in range(n)})


@pytest.mark.parametrize("text,n,exp", [
    ('{"1": 0.9, "2": 0.1}', 2, [0.9, 0.1]),
    ('blah ```json\n{"[1]": 1, "cand 3": "0.5"}\n``` end', 3, [1.0, 0.0, 0.5]),
    ('{"1": 0.9, "9": 1.0, "x": 0.3, "2": "high"}', 2, [0.9, 0.0]),
    ("no json here", 2, [0.0, 0.0]),
    ("{broken", 2, [0.0, 0.0]),
])
def test_llm_parse(text, n, exp):
    assert LLMJudge.parse(text, n) == exp


def test_llm_batching_and_prompt():
    be = FakeBackend()
    j = LLMJudge(be, batch_size=10)
    ev = [Passage(99, "Prev", "earlier evidence")]
    s = j("Who?", ev, CANDS, Q)
    assert len(s) == 25 and j.calls == 3 and len(be.prompts) == 3
    assert s[:3] == [0.9, 0.1, 0.9] and s[20] == 0.9
    assert "Who?" in be.prompts[0] and "[E1] Prev: earlier evidence" in be.prompts[0]
    assert "[5] T24" in be.prompts[2]


def test_llm_cache_memory_and_disk(tmp_path):
    path = str(tmp_path / "cache.jsonl")
    be = FakeBackend()
    j = LLMJudge(be, batch_size=5, cache_path=path)
    s1 = j("Who?", [], CANDS[:10])
    s2 = j("Who?", [], CANDS[:10])
    assert s1 == s2 and len(be.prompts) == 2 and j.calls == 2
    be2 = FakeBackend(text="{}")
    j2 = LLMJudge(be2, batch_size=5, cache_path=path)  # reload from disk
    assert j2("Who?", [], CANDS[:10]) == s1 and be2.prompts == []
    assert j2("Other?", [], CANDS[:1]) == [0.0] and len(be2.prompts) == 1


def test_llm_retries_and_failures_not_cached(tmp_path):
    be = FakeBackend(fail=1)
    j = LLMJudge(be, batch_size=10, retries=2)
    assert j("Q", [], CANDS[:2]) == [0.9, 0.1] and len(be.prompts) == 2
    path = str(tmp_path / "c.jsonl")
    be = FakeBackend(fail=10)
    j = LLMJudge(be, batch_size=10, retries=1, cache_path=path)
    assert j("Q", [], CANDS[:2]) == [0.0, 0.0] and "boom" in j.last_error
    be.fail = 0
    assert j("Q", [], CANDS[:2]) == [0.9, 0.1]  # failure was not cached


class _Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, dict(self.headers), body))
        out = {"choices": [{"message": {"content": '<think>{"1": 0.0}</think>{"1": 0.8, "2": 0.2}'}}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_openai():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _Handler.seen.clear()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()
    srv.server_close()


def test_openai_compatible_backend(fake_openai, monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-test")
    be = openai_compatible_backend(fake_openai, model="qwen", api_key_env="MY_KEY")
    j = LLMJudge(be)
    assert j("Q", [], CANDS[:2]) == [0.8, 0.2]
    path, headers, body = _Handler.seen[0]
    assert path == "/v1/chat/completions" and body["model"] == "qwen" and body["temperature"] == 0.0
    assert headers["Authorization"] == "Bearer sk-test"
    monkeypatch.delenv("MY_KEY")
    be("x")
    assert "Authorization" not in _Handler.seen[-1][1]


def test_make_judge_factory(fake_openai):
    assert make_judge("none") is None
    assert isinstance(make_judge("oracle"), OracleJudge)
    assert isinstance(make_judge("noisy", fp=0.1), NoisyOracleJudge)
    assert isinstance(make_judge("lexrel"), LexicalRelevanceJudge)
    j = make_judge("openai", base_url=fake_openai, model="m", api_key_env=None)
    assert isinstance(j, LLMJudge) and j("Q", [], CANDS[:2]) == [0.8, 0.2]
    f = lambda q, e, c, query=None: [1.0] * len(c)  # noqa: E731
    assert make_judge(f) is f
    with pytest.raises(ValueError):
        make_judge("bogus")
