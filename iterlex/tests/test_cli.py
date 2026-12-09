"""CLI smoke tests via subprocess (no network, no LLM)."""
import json
import os
import subprocess

from conftest import ZH_DEMO

Q1 = "Where was the director of Alpha Film born?"


def cli(py, env, *args, ok=True):
    r = subprocess.run([py, "-m", "iterlex.cli", *args], capture_output=True, text=True, env=env, timeout=120)
    if ok:
        assert r.returncode == 0, r.stderr
    return r


def test_help(py, cli_env):
    out = cli(py, cli_env, "--help").stdout
    for c in ("index", "search", "eval", "audit", "serve"):
        assert c in out


def test_index_search_audit(py, cli_env, corpus_files, tmp_path):
    idx = str(tmp_path / "idx")
    meta = json.loads(cli(py, cli_env, "index", "--corpus", corpus_files[0], "--out", idx).stdout)
    assert meta["passages"] == 12 and os.path.exists(os.path.join(idx, "meta.json"))
    r = cli(py, cli_env, "search", "--index", idx, "--q", Q1, "--judge", "oracle", "--gold", "a1,a2",
            "--C", "2", "--json")
    res = json.loads(r.stdout)
    assert [e["doc_id"] for e in res["evidence"]] == ["a1", "a2"]
    txt = cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--q", "Oslo?", "--judge", "lexrel").stdout
    assert txt.count("Q: ") == 2 and "round 0" in txt
    a = cli(py, cli_env, "audit", "--index", idx).stdout
    assert "scanned 12 passages" in a
    aj = json.loads(cli(py, cli_env, "audit", "--index", idx, "--json", "--no-attack-module").stdout)
    assert aj["n_passages"] == 12


def test_config_file_and_overrides(py, cli_env, corpus_files, tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"judge": "oracle", "C": 2, "engine": {"max_rounds": 1}}))
    res = json.loads(cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--gold", "a1,a2",
                         "--config", str(cfg), "--json").stdout)
    assert len(res["trace"]["rounds"]) == 1 and res["trace"]["n_judged"] == 2
    res = json.loads(cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--gold", "a1,a2",
                         "--config", str(cfg), "--rounds", "3", "--json").stdout)
    assert len(res["trace"]["rounds"]) > 1


def test_eval_custom(py, cli_env, corpus_files, tmp_path):
    out, summ = str(tmp_path / "run.jsonl"), str(tmp_path / "s.json")
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "oracle", "--C", "2", "--out", out, "--summary-json", summ)
    assert "AE@5" in r.stdout and "all" in r.stdout
    rows = [json.loads(x) for x in open(out)]
    assert len(rows) == 2 and all("trace" in x for x in rows)
    assert json.load(open(summ))["all"]["AE@5"]["mean"] == 1.0
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--method", "bm25", "--out", out)
    assert "method=bm25" in r.stdout


def test_eval_zh_demo(py, cli_env, tmp_path):
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", os.path.join(ZH_DEMO, "corpus.jsonl"),
            "--queries", os.path.join(ZH_DEMO, "queries.jsonl"), "--lang", "zh", "--tokenizer", "bigram",
            "--judge", "oracle", "--C", "3", "--out", str(tmp_path / "zh.jsonl"))
    assert "100.00" in r.stdout


def test_errors(py, cli_env):
    r = cli(py, cli_env, "search", "--q", "x", ok=False)
    assert r.returncode != 0 and "--index" in r.stderr
    r = cli(py, cli_env, "search", "--corpus", "x.jsonl", "--judge", "bogus", "--q", "x", ok=False)
    assert r.returncode != 0
