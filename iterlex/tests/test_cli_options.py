"""CLI options for the noisy-judge --sigma / --noise-seed,
the lexrel threshold on Chinese indexes, --output-rule, and table/trace cosmetics
(no network, no LLM)."""
import json
import os

from conftest import ZH_DEMO
from test_cli_judges import Q1, cli, search_json

from iterlex import cli as iterlex_cli
from iterlex.metrics import fmt_table, summarize
from iterlex.service import format_text

ZH_CORPUS = os.path.join(ZH_DEMO, "corpus.jsonl")
ZH_Q = "电影《青石桥》的导演出生在哪个城市？"


def _decisions(res):
    return [(c["doc_id"], c["accepted"]) for rd in res["trace"]["rounds"] for c in rd["candidates"]]


def test_noise_seed_changes_and_fixes_decisions(py, cli_env, corpus_files):
    base = ("--judge", "noisy", "--gold", "a1,a2", "--fp", "0.5", "--fn", "0.5")
    runs = {s: _decisions(search_json(py, cli_env, corpus_files[0], *base, "--noise-seed", str(s))[0])
            for s in (0, 1, 2, 3)}
    assert len({tuple(v) for v in runs.values()}) > 1  # the seed changes the simulated decisions
    again = _decisions(search_json(py, cli_env, corpus_files[0], *base, "--noise-seed", "2")[0])
    assert again == runs[2]  # ... and a given seed reproduces them exactly
    default = _decisions(search_json(py, cli_env, corpus_files[0], *base)[0])
    assert default == runs[0]  # default seed is 0


def test_sigma_adds_score_noise(py, cli_env, corpus_files):
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "noisy", "--gold", "a1,a2", "--sigma", "0.2")
    scores = [c["score"] for rd in res["trace"]["rounds"] for c in rd["candidates"]]
    assert any(0.0 < s < 1.0 for s in scores)
    res, _ = search_json(py, cli_env, corpus_files[0], "--judge", "noisy", "--gold", "a1,a2")
    assert all(c["score"] in (0.0, 1.0) for rd in res["trace"]["rounds"] for c in rd["candidates"])


def test_noise_options_from_config():
    ap = iterlex_cli.build_parser()
    o = iterlex_cli._resolve(ap.parse_args(["search", "--q", "x", "--judge", "noisy", "--sigma", "0.1",
                                            "--noise-seed", "7"]))
    kw = iterlex_cli._judge_kwargs(o)
    assert (kw["sigma"], kw["noise_seed"]) == (0.1, 7)
    from iterlex.service import make_judge

    j = make_judge("noisy", **kw)
    assert (j.sigma, j.seed) == (0.1, 7)


def test_noise_options_config_file(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"judge": "noisy", "sigma": 0.3, "noise_seed": 5}))
    ap = iterlex_cli.build_parser()
    kw = iterlex_cli._judge_kwargs(iterlex_cli._resolve(ap.parse_args(["search", "--q", "x", "--config", str(cfg)])))
    assert (kw["sigma"], kw["noise_seed"]) == (0.3, 5)
    kw = iterlex_cli._judge_kwargs(iterlex_cli._resolve(
        ap.parse_args(["search", "--q", "x", "--config", str(cfg), "--noise-seed", "1"])))
    assert kw["noise_seed"] == 1  # command line wins


def test_lexrel_zh_default_tau(py, cli_env):
    base = ("search", "--corpus", ZH_CORPUS, "--lang", "zh", "--tokenizer", "bigram", "--q", ZH_Q,
            "--judge", "lexrel", "--C", "3", "--json")
    r = cli(py, cli_env, *base)
    assert "tau defaults to 0.3" in r.stderr
    assert json.loads(r.stdout)["evidence"]  # tau 0.3: lexrel accepts passages on the bigram index
    r = cli(py, cli_env, *base, "--tau", "0.5")
    assert "tau defaults" not in r.stderr
    assert json.loads(r.stdout)["evidence"] == []  # an explicit tau is respected


def test_lexrel_en_keeps_engine_default(py, cli_env, corpus_files):
    _, r = search_json(py, cli_env, corpus_files[0], "--judge", "lexrel")
    assert "tau defaults" not in r.stderr


def test_output_rule_flag(py, cli_env, corpus_files):
    ap = iterlex_cli.build_parser()
    o = iterlex_cli._resolve(ap.parse_args(["search", "--q", "x", "--output-rule", "judged"]))
    assert o["engine"]["output_rule"] == "judged"
    # fn = 1 rejects every gold passage: with "judged" the rejected candidates (judged, all score 0) are
    # ranked by retrieval rank before the back-fill; the default ranks the BM25 back-fill only
    base = ("--judge", "noisy", "--gold", "a1,a2", "--fn", "1.0", "--k", "20")
    acc, _ = search_json(py, cli_env, corpus_files[0], *base)
    jud, _ = search_json(py, cli_env, corpus_files[0], *base, "--output-rule", "judged")
    judged = [c["doc_id"] for rd in jud["trace"]["rounds"] for c in rd["candidates"]]
    assert [r["doc_id"] for r in jud["ranking"]][:len(judged)] == judged
    assert _decisions(acc) == _decisions(jud)  # search itself is unchanged
    r = cli(py, cli_env, "search", "--corpus", corpus_files[0], "--q", Q1, "--output-rule", "bogus", ok=False)
    assert r.returncode != 0


def test_eval_table_prints_dash_for_undefined_precision(py, cli_env, corpus_files):
    r = cli(py, cli_env, "eval", "--dataset", "custom", "--corpus", corpus_files[0], "--queries", corpus_files[1],
            "--judge", "none")
    assert "nan" not in r.stdout
    table = [ln for ln in r.stdout.splitlines() if ln.startswith("all")]
    assert table and table[0].split()[-2] == "-"  # acc_prec column; n_judged stays numeric


def test_fmt_table_dash_unit():
    rows = [{"hops": 2, "R@5": 1.0, "acc_prec": float("nan"), "n_judged": 0}]
    txt = fmt_table(summarize(rows, keys=("R@5", "acc_prec", "n_judged"), ci=False),
                    keys=("R@5", "acc_prec", "n_judged"))
    assert "nan" not in txt and txt.splitlines()[-1].split()[3] == "-"


def test_format_text_pluralisation():
    def res(n_rej):
        cands = [{"doc_id": f"d{i}", "title": "t", "score": 0.0, "accepted": False} for i in range(n_rej)]
        return {"question": "q", "evidence": [], "ranking": [],
                "trace": {"stop_reason": "x", "n_judged": n_rej, "seconds": 0.0,
                          "rounds": [{"round": 0, "expansion_terms": [], "expanded_from": [], "candidates": cands}]}}
    assert "(1 candidate rejected)" in format_text(res(1))
    assert "(2 candidates rejected)" in format_text(res(2))
    assert "(0 candidates rejected)" in format_text(res(0))
