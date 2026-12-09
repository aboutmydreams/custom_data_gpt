"""CLI tests for every judge type and preset (no network, no real LLM).

LLM judges are exercised against fakes:
- ``claude`` (CLI backend): a fake ``claude`` executable put first on PATH;
- ``claude --claude-backend sdk``: ``service.anthropic_backend`` monkeypatched, CLI run in-process;
- ``openai``: a local stdlib HTTP server speaking ``/v1/chat/completions``.
All fakes score a candidate 0.9 if its title is one of the two gold titles of Q1, else 0.05.
"""
import json
import os
import re
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from iterlex import cli as iterlex_cli

Q1 = "Where was the director of Alpha Film born?"
GOLD_TITLES = ("Alpha Film", "Zorblat Quenn")


def fake_scores(prompt: str) -> str:
    """What an obedient LLM judge would return for the LLMJudge prompt."""
    cands = prompt.split("Candidate passages:", 1)[-1]
    out = {}
    for m in re.finditer(r"^\[(\d+)\] ([^:\n]*):", cands, re.M):
        out[m.group(1)] = 0.9 if m.group(2).strip() in GOLD_TITLES else 0.05
    return json.dumps(out)


def cli(py, env, *args, ok=True, cwd=None):
    r = subprocess.run([py, "-m", "iterlex.cli", *args], capture_output=True, text=True, env=env,
                       timeout=120, cwd=cwd)
    if ok:
        assert r.returncode == 0, r.stderr
    return r


def search_json(py, env, corpus, *extra):
    r = cli(py, env, "search", "--corpus", corpus, "--q", Q1, "--C", "3", "--json", *extra)
    return json.loads(r.stdout), r


def ev_ids(res):
    return [e["doc_id"] for e in res["evidence"]]


# --------------------------------------------------------------------------- simulated judges
def test_noisy_search_fn_fp_flags(py, cli_env, corpus_files):
    """Regression: `--fn` used to collide with the sub-command dispatch attribute."""
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "noisy", "--gold", "a1,a2")
    assert ev_ids(res) == ["a1", "a2"]  # fp = fn = 0 -> identical to the oracle
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "noisy", "--gold", "a1,a2", "--fn", "1.0")
    assert ev_ids(res) == []  # every gold rejected
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "noisy", "--gold", "a1,a2",
                         "--fp", "1.0", "--fn", "0")
    assert res["trace"]["rounds"][0]["candidates"] and all(
        c["accepted"] for c in res["trace"]["rounds"][0]["candidates"])  # fp = 1 accepts every candidate


def test_noisy_fn_from_config(py, cli_env, corpus_files, tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"judge": "noisy", "fn": 1.0}))
    res, _ = search_json(py, cli_env, corpus_files[0], "--gold", "a1,a2", "--config", str(cfg))
    assert ev_ids(res) == []
    res, _ = search_json(py, cli_env, corpus_files[0], "--gold", "a1,a2", "--config", str(cfg), "--fn", "0")
    assert ev_ids(res) == ["a1", "a2"]  # command line wins over --config


def test_noisy_eval(py, cli_env, corpus_files, tmp_path):
    base = ["eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "noisy", "--C", "2"]
    summ = str(tmp_path / "s.json")
    cli(py, cli_env, *base, "--fp", "0.1", "--fn", "0.0", "--summary-json", summ)
    assert json.load(open(summ))["all"]["AE@5"]["mean"] == 1.0
    cli(py, cli_env, *base, "--fn", "1.0", "--summary-json", summ)
    assert json.load(open(summ))["all"]["n_judged"]["mean"] == 2.0  # nothing accepted -> stop after round 0


def test_oracle_and_noisy_need_gold(py, cli_env, corpus_files):
    for judge in ("oracle", "noisy"):
        r = cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--judge", judge, ok=False)
        assert r.returncode != 0 and "--gold" in r.stderr
    r = cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--judge", "oracle",
            "--gold", "nope", ok=False)
    assert r.returncode != 0 and "nope" in r.stderr
    res, r = search_json(py, cli_env, corpus_files[0], "--judge", "oracle", "--gold", "a1,a2,nope")
    assert "nope" in r.stderr and "warning" in r.stderr and ev_ids(res) == ["a1", "a2"]
    _, r = search_json(py, cli_env, corpus_files[0], "--judge", "lexrel", "--gold", "a1")
    assert "ignored" in r.stderr


# --------------------------------------------------------------------------- free judges
def test_none_judge_is_bm25(py, cli_env, corpus_files, tmp_path):
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "none")
    assert res["evidence"] == [] and res["ranking"] and res["trace"]["n_judged"] == 0
    txt = cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--judge", "none").stdout
    assert "Top passages (BM25)" in txt
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "none")
    assert "method=bm25" in r.stdout and "judge=none" in r.stdout


def test_lexrel_search_and_eval(py, cli_env, corpus_files):
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "lexrel", "--tau", "0.3")
    assert res["evidence"] and res["trace"]["rounds"]
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "lexrel", "--method", "rerank", "--rerank-depth", "5")
    assert "method=rerank" in r.stdout and "judge=lexrel" in r.stdout


@pytest.mark.parametrize("preset", ["fast", "balanced", "sag2"])
def test_presets_oracle(py, cli_env, corpus_files, preset):
    res, _ = search_json(py, cli_env, corpus_files[0], "--preset", preset, "--judge", "oracle", "--gold", "a1,a2")
    assert set(ev_ids(res)) == {"a1", "a2"}


def test_eval_writes_nothing_without_out(py, cli_env, corpus_files, tmp_path):
    work = tmp_path / "cwd"
    work.mkdir()
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "oracle", "--C", "2", cwd=str(work))
    assert "not written" in r.stdout and os.listdir(work) == []


# --------------------------------------------------------------------------- LLM judges with fakes
FAKE_CLAUDE = """#!{py}
import json, re, sys
GOLD = {gold!r}
prompt = sys.stdin.read()
open({log!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
cands = prompt.split("Candidate passages:", 1)[-1]
print(json.dumps({{m.group(1): (0.9 if m.group(2).strip() in GOLD else 0.05)
                  for m in re.finditer(r"^\\[(\\d+)\\] ([^:\\n]*):", cands, re.M)}}))
"""


@pytest.fixture
def fake_claude_env(cli_env, tmp_path, py):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = str(tmp_path / "claude_argv.jsonl")
    exe = bindir / "claude"
    exe.write_text(FAKE_CLAUDE.format(py=py, gold=GOLD_TITLES, log=log))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    env = dict(cli_env, PATH=str(bindir) + os.pathsep + cli_env.get("PATH", ""))
    return env, log


def test_claude_cli_judge_with_fake_binary(py, fake_claude_env, corpus_files, tmp_path):
    env, log = fake_claude_env
    cache = str(tmp_path / "cache.jsonl")
    res, _ = search_json(py, env, corpus_files[0], "--judge", "claude", "--model", "fakemodel", "--cache", cache)
    assert ev_ids(res) == ["a1", "a2"]
    calls = [json.loads(x) for x in open(log)]
    assert calls and all(c[c.index("--model") + 1] == "fakemodel" for c in calls)
    n_cached = len(open(cache).readlines())
    assert n_cached == len(calls)
    res2, _ = search_json(py, env, corpus_files[0], "--judge", "claude", "--model", "fakemodel", "--cache", cache)
    assert res2["evidence"] == res["evidence"] and len(open(log).readlines()) == len(calls)  # served from cache
    r = cli(py, env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "claude", "--C", "2")
    assert "LLM calls:" in r.stdout


def test_claude_sdk_judge_monkeypatched(monkeypatch, capsys, corpus_files):
    from iterlex import service

    seen = []

    def fake_backend(model="claude-haiku-5-5", max_tokens=512):
        seen.append(model)
        return fake_scores

    monkeypatch.setattr(service, "anthropic_backend", fake_backend)
    iterlex_cli.main(["search", "--corpus", corpus_files[0], "--q", Q1, "--C", "3", "--json",
                      "--judge", "claude", "--claude-backend", "sdk", "--model", "claude-fake"])
    res = json.loads(capsys.readouterr().out)
    assert ev_ids(res) == ["a1", "a2"] and seen == ["claude-fake"]


class _ChatHandler(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "model": body["model"],
                                    "auth": self.headers.get("Authorization")})
        text = "<think>reasoning that must be stripped {\"1\": 0}</think>" + fake_scores(body["messages"][0]["content"])
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def chat_server():
    _ChatHandler.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1", _ChatHandler.requests
    srv.shutdown()


def test_openai_judge_against_local_server(py, cli_env, corpus_files, chat_server):
    url, reqs = chat_server
    env = dict(cli_env, NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost", FAKE_KEY="sekrit")
    res, _ = search_json(py, env, corpus_files[0], "--judge", "openai", "--base-url", url, "--model", "qwen-fake",
                         "--api-key-env", "FAKE_KEY")
    assert ev_ids(res) == ["a1", "a2"]
    assert reqs and all(r["path"] == "/v1/chat/completions" and r["model"] == "qwen-fake" for r in reqs)
    assert all(r["auth"] == "Bearer sekrit" for r in reqs)


def test_custom_judge_example_fake_backend(py, cli_env, tmp_path):
    """examples/custom_judge.py must not call any LLM unless a backend is named explicitly."""
    ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "custom_judge.py")
    env = dict(cli_env, PATH="")  # no `claude` binary reachable even if installed
    r = subprocess.run([sys.executable, ex], capture_output=True, text=True, env=env, timeout=120,
                       cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "backend: fake" in r.stdout and "LLM calls:" in r.stdout
    assert os.listdir(tmp_path) == []  # cache goes to a temp dir, not the CWD
