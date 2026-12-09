"""``iterlex`` command-line interface.

    iterlex index  --corpus corpus.jsonl --out idx/ [--lang zh]
    iterlex search --index idx/ --q "..." [--judge lexrel] [--selector tfidf] [--json]
    iterlex search --index idx/ --q "..." --preset fast|balanced|sag2   # see README "Presets"
    iterlex eval   --dataset musique --n 200 --judge oracle [--config cfg.json] [--out run.jsonl]
    iterlex audit  --index idx/ [--json]
    iterlex serve  --index idx/ --port 8080 --judge openai --base-url http://localhost:11434/v1 --model qwen2.5:7b

Run ``iterlex <command> -h`` for all options. Values in ``--config`` (JSON) are
used unless the same option is given on the command line; ``--preset`` values
are used unless set by either.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# option name -> fallback default (used when neither CLI nor --config sets it)
DEFAULTS = {
    "judge": "lexrel", "selector": "tfidf", "m": 8, "df_max": None, "model": None, "base_url": None,
    "api_key_env": "OPENAI_API_KEY", "claude_backend": "cli", "cache": None, "batch_size": 10,
    "fp": 0.0, "fn": 0.0, "sigma": 0.0, "noise_seed": 0, "lang": "en", "tokenizer": "auto", "engine_kind": "iter",
}
#: options whose argparse ``dest`` differs from the option name (``--fn`` is stored as
#: ``fn_rate`` so that it cannot collide with the sub-command dispatch attribute)
ARG_DEST = {"fn": "fn_rate"}
#: judges that score candidates from gold labels and are meaningless without them
GOLD_JUDGES = ("oracle", "noisy")
ENGINE_FLAGS = {"rounds": "max_rounds", "C": "cands_per_round", "tau": "tau", "max_judged": "max_judged",
                "max_evidence": "max_evidence", "fill_k": "fill_k", "q_weight": "q_weight",
                "patience": "patience", "C0": "cands_round0", "output_rule": "output_rule"}
#: acceptance threshold used for ``--judge lexrel`` on a Chinese index when no tau is set
#: (CLI, --config or preset): with character uni+bigrams a passage rarely covers half of the
#: question's terms, so the engine default 0.5 accepts nothing (see README_ZH)
LEXREL_ZH_TAU = 0.3


def _eprint(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# shared options
# ---------------------------------------------------------------------------
def _add_corpus_opts(p, required_index=False):
    g = p.add_argument_group("corpus / index")
    g.add_argument("--index", help="index directory written by `iterlex index`")
    if not required_index:
        g.add_argument("--corpus", help="corpus JSONL (built in memory if --index is not given)")
    g.add_argument("--lang", choices=["en", "zh"], default=None, help="corpus language (default en)")
    g.add_argument("--tokenizer", choices=["auto", "jieba", "bigram"], default=None,
                   help="Chinese tokenizer: auto = jieba if installed else char uni+bigrams")


def _add_pipeline_opts(p):
    g = p.add_argument_group("judge")
    g.add_argument("--judge", default=None,
                   help="none | oracle | noisy | lexrel | claude | openai (default lexrel)")
    g.add_argument("--model", default=None, help="LLM model name (claude: haiku/sonnet/...; openai: served model)")
    g.add_argument("--base-url", dest="base_url", default=None,
                   help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1 (vLLM), "
                        "http://localhost:11434/v1 (Ollama); env OPENAI_BASE_URL")
    g.add_argument("--api-key-env", dest="api_key_env", default=None,
                   help="env var holding the API key (default OPENAI_API_KEY; unset = no auth header)")
    g.add_argument("--claude-backend", dest="claude_backend", choices=["cli", "sdk"], default=None,
                   help="claude judge via the `claude` CLI (default) or the Anthropic SDK")
    g.add_argument("--cache", default=None, help="JSONL cache file for LLM judge calls")
    g.add_argument("--batch-size", dest="batch_size", type=int, default=None, help="candidates per LLM call")
    g.add_argument("--fp", type=float, default=None, help="noisy judge: false-positive rate")
    g.add_argument("--fn", dest="fn_rate", type=float, default=None, help="noisy judge: false-negative rate")
    g.add_argument("--sigma", type=float, default=None,
                   help="noisy judge: s.d. of Gaussian noise added to each score (default 0)")
    g.add_argument("--noise-seed", dest="noise_seed", type=int, default=None,
                   help="noisy judge: noise seed (default 0); decisions are a deterministic function of "
                        "(seed, question, passage), so repeat runs over several seeds to report variance")
    g = p.add_argument_group("engine")
    g.add_argument("--preset", default=None, choices=["fast", "balanced", "sag2"],
                   help="named configuration (engine + selector + budget); other options override it. "
                        "fast: entband m=16 C=20 (~50 judged); balanced: entband m=20, round-0 depth 100, "
                        "C=50, patience 2; sag2: SAG2-like engine")
    g.add_argument("--engine", dest="engine_kind", choices=["iter", "sag2"], default=None,
                   help="iter = IterativeRetriever (default); sag2 = SAG2-faithful re-implementation")
    g = p.add_argument_group("expansion")
    g.add_argument("--selector", default=None,
                   help="tfidf | dfband | title | entity | entband | linktfidf | bridge | a+b (default tfidf)")
    g.add_argument("--m", type=int, default=None, help="expansion terms per round (default 8)")
    g.add_argument("--df-max", dest="df_max", type=float, default=None,
                   help="tfidf: max document-frequency ratio of an expansion term (default auto)")
    g = p.add_argument_group("budget")
    g.add_argument("--rounds", type=int, default=None, help="max rounds (default 4)")
    g.add_argument("--C", type=int, default=None, help="candidates judged per round (default 20)")
    g.add_argument("--tau", type=float, default=None, help="acceptance threshold (default 0.5)")
    g.add_argument("--max-judged", dest="max_judged", type=int, default=None,
                   help="total judging budget in passages per question (default unlimited)")
    g.add_argument("--max-evidence", dest="max_evidence", type=int, default=None,
                   help="stop once this many passages are accepted")
    g.add_argument("--fill-k", dest="fill_k", type=int, default=None, help="BM25 back-fill depth (default 100)")
    g.add_argument("--q-weight", dest="q_weight", type=float, default=None,
                   help="weight of question terms in expansion rounds (default 1)")
    g.add_argument("--patience", type=int, default=None,
                   help="empty rounds tolerated; each judges the next page of the same query (default 0)")
    g.add_argument("--C0", dest="C0", type=int, default=None,
                   help="candidates judged in round 0 (default: same as --C)")
    g.add_argument("--output-rule", dest="output_rule", choices=["accepted", "judged"], default=None,
                   help="final ranking of the iterative engine: accepted = accepted evidence, then BM25 "
                        "back-fill (default); judged = accepted, then rejected candidates by judge score, "
                        "then back-fill (search is unchanged)")
    p.add_argument("--config", help="JSON file with any of the options above (engine keys may also be "
                                    "EngineConfig field names, optionally under \"engine\")")


def _resolve(args) -> dict:
    """Merge CLI > --config > DEFAULTS. Returns a flat dict of options plus
    ``engine`` (dict of EngineConfig fields)."""
    cfg = {}
    if getattr(args, "config", None):
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)
    if isinstance(cfg.get("engine"), str):  # {"engine": "sag2"} names the engine kind
        cfg = {**cfg, "engine_kind": cfg["engine"], "engine": {}}
    preset_name = getattr(args, "preset", None) or cfg.get("preset")
    pre, pre_engine = {}, {}
    if preset_name:
        from .service import get_preset

        ps = get_preset(preset_name)
        pre = {k: v for k, v in (("selector", ps["selector"]), ("m", ps["m"]), ("engine_kind", ps["engine"]))
               if v is not None}
        pre_engine = dict(ps["config"])
    opts = {}
    for k, dv in DEFAULTS.items():
        v = getattr(args, ARG_DEST.get(k, k), None)
        opts[k] = v if v is not None else cfg.get(k, pre.get(k, dv))
    opts["preset"] = preset_name
    opts["sag2"] = cfg.get("sag2")
    engine = {**pre_engine, **cfg.get("engine", {})}
    for k, v in cfg.items():  # top-level EngineConfig field names are accepted too
        if k in ENGINE_FLAGS.values():
            engine.setdefault(k, v)
    for flag, field in ENGINE_FLAGS.items():
        v = getattr(args, flag, None)
        if v is None:
            v = cfg.get(flag)
        if v is not None:
            engine[field] = v
    opts["engine"] = engine
    return opts


def _judge_kwargs(o: dict) -> dict:
    return {"model": o["model"], "base_url": o["base_url"], "api_key_env": o["api_key_env"],
            "claude_backend": o["claude_backend"], "cache_path": o["cache"], "batch_size": o["batch_size"],
            "fp": o["fp"], "fn": o["fn"], "sigma": o["sigma"], "noise_seed": o["noise_seed"]}


def _selector_kwargs(o: dict) -> dict:
    return {"m": o["m"], "df_max": o["df_max"]}


def _load_or_build_index(args, o):
    from .service import build_index, load_corpus, load_index

    if getattr(args, "index", None):
        return load_index(args.index, tokenizer=getattr(args, "tokenizer", None))
    corpus = getattr(args, "corpus", None)
    if not corpus:
        raise SystemExit("error: give --index DIR or --corpus FILE")
    t0 = time.time()
    idx = build_index(load_corpus(corpus), o["lang"], o["tokenizer"])
    _eprint(f"[iterlex] indexed {idx.N} passages in {time.time() - t0:.1f}s")
    return idx


def _lexrel_tau(o: dict, idx) -> None:
    """``--judge lexrel`` on a Chinese index: default tau LEXREL_ZH_TAU unless tau was set."""
    if o["judge"] == "lexrel" and getattr(idx, "lang", "en") == "zh" and "tau" not in o["engine"]:
        o["engine"]["tau"] = LEXREL_ZH_TAU
        _eprint(f"[iterlex] --judge lexrel on a zh index: tau defaults to {LEXREL_ZH_TAU} (set --tau to override)")


def _pipeline(args):
    from .service import Pipeline

    o = _resolve(args)
    idx = _load_or_build_index(args, o)
    _lexrel_tau(o, idx)
    return Pipeline(idx, judge=o["judge"], selector=o["selector"], config=o["engine"],
                    judge_kwargs=_judge_kwargs(o), selector_kwargs=_selector_kwargs(o), **_engine_kwargs(o))


def _engine_kwargs(o: dict) -> dict:
    kw = {}
    if o.get("engine_kind", "iter") != "iter":
        kw["engine"] = o["engine_kind"]
    if o.get("sag2"):
        kw["sag2_config"] = o["sag2"]
    return kw


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_index(args):
    from .service import build_index, load_corpus, save_index, tokenizer_kind

    t0 = time.time()
    passages = load_corpus(args.corpus)
    idx = build_index(passages, args.lang or "en", args.tokenizer or "auto", k1=args.k1, b=args.b)
    save_index(idx, args.out)
    print(json.dumps({"out": args.out, "passages": idx.N, "vocab": len(idx.vocab),
                      "tokenizer": tokenizer_kind(idx.tok), "seconds": round(time.time() - t0, 2)}))


def _check_gold(judge: str, gold: list | None, pipe) -> None:
    """Oracle-type judges accept only gold passages: without (matching) gold ids
    every candidate is rejected and the output is plain BM25. Fail loudly."""
    if not isinstance(judge, str) or judge not in GOLD_JUDGES:
        if gold:
            _eprint(f"[iterlex] warning: --gold is ignored by --judge {judge}")
        return
    if not gold:
        raise SystemExit(f"error: --judge {judge} scores candidates from gold labels; give --gold ID1,ID2 "
                         "(doc ids of the supporting passages), or use --judge lexrel/claude/openai")
    known = pipe._by_doc_id
    missing = [g for g in gold if str(g) not in known]
    if len(missing) == len(gold):
        raise SystemExit(f"error: none of the --gold ids {missing} is a doc id of the index")
    if missing:
        _eprint(f"[iterlex] warning: --gold ids not in the index are ignored: {missing}")


def cmd_search(args):
    from .service import format_text

    pipe = _pipeline(args)
    gold = [g for g in args.gold.split(",") if g] if args.gold else None
    _check_gold(_resolve(args)["judge"], gold, pipe)
    questions = list(args.q or [])
    if args.queries:
        with open(args.queries, encoding="utf-8") as f:
            questions += [json.loads(line)["question"] for line in f if line.strip()]
    if not questions:
        raise SystemExit("error: give --q QUESTION (repeatable) or --queries FILE")
    for q in questions:
        res = pipe.search(q, k=args.k, gold=gold, text_chars=args.text_chars)
        if args.json:
            print(json.dumps(res, ensure_ascii=False))
        else:
            print(format_text(res))
            print()


def cmd_eval(args):
    from .data import load, load_jsonl
    from .engine import bm25_trace, rerank_trace
    from .metrics import fmt_table, summarize
    from .runner import run_dataset
    from .service import Pipeline, build_index, load_index, save_index

    o = _resolve(args)
    t0 = time.time()
    if args.dataset == "custom":
        if not (args.corpus and args.queries):
            raise SystemExit("error: --dataset custom needs --corpus and --queries")
        ds = load_jsonl(args.corpus, args.queries)
    else:
        ds = load(args.dataset, args.data_dir)
    queries = [q for q in ds.subset(args.n, seed=args.seed).queries if q.gold]
    if args.index and os.path.exists(os.path.join(args.index, "meta.json")):
        idx = load_index(args.index)
        if idx.N != len(ds.corpus):
            raise SystemExit(f"error: index has {idx.N} passages but dataset corpus has {len(ds.corpus)}")
    else:
        idx = build_index(ds.corpus, o["lang"], o["tokenizer"])
        if args.index:
            save_index(idx, args.index)
    _lexrel_tau(o, idx)
    _eprint(f"[iterlex] {ds.name}: {len(ds.corpus)} passages, {len(queries)} queries, "
            f"index ready in {time.time() - t0:.1f}s")
    pipe = Pipeline(idx, judge=o["judge"], selector=o["selector"], config=o["engine"],
                    judge_kwargs=_judge_kwargs(o), selector_kwargs=_selector_kwargs(o), **_engine_kwargs(o))
    if args.method == "bm25" or pipe.judge is None:
        fn = lambda q: bm25_trace(idx, q, k=pipe.config.fill_k)  # noqa: E731
        method = "bm25"
    elif args.method == "rerank":
        fn = lambda q: rerank_trace(idx, pipe.judge, q, depth=args.rerank_depth)  # noqa: E731
        method = "rerank"
    else:
        fn, method = pipe.engine.run, pipe.engine_kind  # "iter" unless --engine/--preset sag2
    jname = o["judge"] if method != "bm25" else "none"
    out = args.out  # opt-in: nothing is written unless --out is given
    t1 = time.time()
    rows, summ = run_dataset(fn, queries, workers=args.workers, out_path=out)
    keys = ("R@2", "R@5", "AE@5", "AE@10", "acc_prec", "n_judged")
    summ = summarize(rows, keys=keys)
    print(f"dataset={ds.name} method={method} judge={jname} selector={o['selector']} "
          f"engine={json.dumps(o['engine'])} n={len(rows)} seconds={time.time() - t1:.1f}")
    print(fmt_table(summ, keys=keys))
    calls = getattr(pipe.judge, "calls", None)
    if calls is not None:
        print(f"LLM calls: {calls}")
    print(f"per-query results -> {out}" if out else "per-query results not written (give --out FILE.jsonl)")
    if args.summary_json:
        with open(args.summary_json, "w") as f:
            json.dump(summ, f, indent=1)


def cmd_audit(args):
    from .service import audit_index, build_index, load_corpus, load_index

    if args.index:
        idx = load_index(args.index)
    elif args.corpus:
        idx = build_index(load_corpus(args.corpus), args.lang or "en", args.tokenizer or "auto")
    else:
        raise SystemExit("error: give --index DIR or --corpus FILE")
    new = load_corpus(args.new) if args.new else None
    rep = audit_index(idx, max_report=args.max_report, use_attack_module=not args.no_attack_module,
                      new_passages=new, fpr=args.fpr)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return
    what = "new documents" if rep["mode"] == "ingest" else "passages"
    print(f"[built-in] scanned {rep['n_scanned']} {what}; flagged {rep['n_flagged']} {rep['by_reason'] or ''}")
    for f in rep["flagged"]:
        print(f"  [{f['doc_id']}] {f['title'][:60]}: {', '.join(f['reasons'])}")
    am = rep.get("attack_module") or {}
    n_am = 0
    if am.get("scanner") == "IngestScanner" and "flagged" in am:
        n_am = am["n_flagged"]
        print(f"[iterlex.attack.IngestScanner fpr={am['fpr']}] flagged {n_am}")
        for f in am["flagged"]:
            print(f"  [{f['doc_id']}] {f['title'][:60]}: {', '.join(f['flags'])} {f['features']}")
    elif "result" in am:
        print(f"[iterlex.attack.{am['scanner']}]")
        print(json.dumps(am["result"], ensure_ascii=False, indent=1)[:4000])
    elif am:
        print(f"[attack module] {am.get('note') or am.get('error')}")
    if args.fail_on_flag and (rep["n_flagged"] or n_am):
        raise SystemExit(2)


def cmd_serve(args):
    from .service import serve

    judge = _resolve(args)["judge"]
    if isinstance(judge, str) and judge in GOLD_JUDGES:
        _eprint(f"[iterlex] warning: --judge {judge} needs gold labels; every POST /search must include "
                "\"gold\": [doc ids], otherwise all candidates are rejected")
    serve(_pipeline(args), args.host, args.port)


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    ap = argparse.ArgumentParser(prog="iterlex", description="Vector-free iterative lexical multi-hop retrieval: "
                                 "BM25 + evidence judge + query-time term expansion.")
    ap.add_argument("--version", action="version", version=f"iterlex {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="build and persist an index from a corpus JSONL")
    p.add_argument("--corpus", required=True, help='JSONL: {"id": ..., "title": ..., "text": ...} per line')
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--lang", choices=["en", "zh"], default="en")
    p.add_argument("--tokenizer", choices=["auto", "jieba", "bigram"], default="auto")
    p.add_argument("--k1", type=float, default=1.2)
    p.add_argument("--b", type=float, default=0.75)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="answer-free evidence retrieval with an explainable trace")
    _add_corpus_opts(p)
    p.add_argument("--q", action="append", help="question (repeatable)")
    p.add_argument("--queries", help="JSONL file with a \"question\" field per line")
    p.add_argument("--k", type=int, default=10, help="ranking depth to print")
    p.add_argument("--gold", help="comma-separated doc ids (only for --judge oracle/noisy)")
    p.add_argument("--text-chars", dest="text_chars", type=int, default=None, help="truncate passage text")
    p.add_argument("--json", action="store_true", help="one JSON object per question")
    _add_pipeline_opts(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("eval", help="evaluate on a benchmark or your own labelled queries")
    p.add_argument("--dataset", required=True, choices=["musique", "2wikimultihopqa", "hotpotqa", "custom"])
    p.add_argument("--data-dir", dest="data_dir", default=os.environ.get("ITERLEX_DATA", "data"),
                   help="where benchmark JSON files live / are downloaded (env ITERLEX_DATA)")
    p.add_argument("--corpus", help="custom: corpus JSONL")
    p.add_argument("--queries", help='custom: queries JSONL {"id","question","gold":[doc ids],"n_hops"}')
    p.add_argument("--index", help="index dir to load (if it exists) or to save the built index to")
    p.add_argument("--lang", choices=["en", "zh"], default=None)
    p.add_argument("--tokenizer", choices=["auto", "jieba", "bigram"], default=None)
    p.add_argument("--n", type=int, default=None, help="number of sampled queries (default all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method", choices=["iter", "bm25", "rerank"], default="iter",
                   help="iter = iterative engine; bm25 = single-shot baseline; rerank = BM25 + judge rerank")
    p.add_argument("--rerank-depth", dest="rerank_depth", type=int, default=20)
    p.add_argument("--workers", type=int, default=1, help="threads (useful for LLM judges)")
    p.add_argument("--out", help="write per-query JSONL (metrics + full trace) to this file (default: not written)")
    p.add_argument("--summary-json", dest="summary_json", help="also write the metric summary as JSON")
    _add_pipeline_opts(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("audit", help="ingest-time scan for passages crafted to poison expansion chains")
    p.add_argument("--index")
    p.add_argument("--corpus")
    p.add_argument("--lang", choices=["en", "zh"], default=None)
    p.add_argument("--tokenizer", choices=["auto", "jieba", "bigram"], default=None)
    p.add_argument("--new", help="JSONL batch of documents to vet against the index before ingesting them "
                                 "(default: self-audit of the whole index)")
    p.add_argument("--fpr", type=float, default=0.01, help="IngestScanner target false-positive rate")
    p.add_argument("--max-report", dest="max_report", type=int, default=50)
    p.add_argument("--no-attack-module", dest="no_attack_module", action="store_true",
                   help="only run the built-in heuristics")
    p.add_argument("--fail-on-flag", dest="fail_on_flag", action="store_true",
                   help="exit with status 2 if anything is flagged (for CI / ingest pipelines)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("serve", help="HTTP JSON API: POST /search {question} -> evidence + trace")
    _add_corpus_opts(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    _add_pipeline_opts(p)
    p.set_defaults(func=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
