# CLI, HTTP API and index format

All commands: `iterlex <command> -h`. Options shared by `search`, `eval` and
`serve` can also come from `--config cfg.json`; command-line values win.

## `iterlex index`

```bash
iterlex index --corpus corpus.jsonl --out idx/ [--lang en|zh] [--tokenizer auto|jieba|bigram] [--k1 1.2] [--b 0.75]
```

Prints `{"out", "passages", "vocab", "tokenizer", "seconds"}`.

## `iterlex search`

```bash
iterlex search (--index idx/ | --corpus corpus.jsonl [--lang zh]) --q "..." [--q "..."] [--queries q.jsonl]
               [--preset fast|balanced|sag2] [--engine iter|sag2] [--config cfg.json]
               [--judge none|oracle|noisy|lexrel|claude|openai]
               [--fp 0] [--fn 0] [--sigma 0] [--noise-seed 0]               # noisy judge
               [--selector tfidf|dfband|title|entity|entband|linktfidf|bridge|a+b] [--m 8] [--df-max R]
               [--C 20] [--C0 N] [--rounds 4] [--tau 0.5] [--patience 0] [--max-judged N] [--max-evidence N]
               [--fill-k 100] [--q-weight 1] [--output-rule accepted|judged]
               [--k 10] [--text-chars N] [--gold id1,id2] [--json]
```

`iterlex search -h` lists every option with its default; the same judge,
engine and budget options apply to `eval` and `serve`.

Without `--json` a readable trace is printed: per round, the expansion terms,
the passages they came from, the accepted candidates, then the evidence chain.
With `--json`, one object per question (same schema as the HTTP API).
`--gold` is only used by the `oracle`/`noisy` judges; with those judges it is
required (the command exits with an error if it is missing or none of its ids
is a doc id of the index, and warns about ids it cannot find). `iterlex serve`
with an oracle judge warns that every request must carry `"gold"`.

Judge options: `--model`, `--base-url` (env `OPENAI_BASE_URL`), `--api-key-env`
(default `OPENAI_API_KEY`; if the variable is unset no Authorization header is
sent), `--claude-backend cli|sdk`, `--cache FILE`, `--batch-size`, `--fp/--fn`
(noisy judge false-positive / false-negative rates), `--sigma` (s.d. of Gaussian
noise added to each noisy-judge score, default 0) and `--noise-seed` (default 0);
also `"fp"`, `"fn"`, `"sigma"`, `"noise_seed"` in `--config`. The noisy judge's
decisions are a deterministic function of (noise seed, question, passage), so a
run is exactly reproducible and the loop and a rerank baseline see the same
decisions; repeat a simulated-judge evaluation over several `--noise-seed`
values to report its variance.

`--judge lexrel` scores the fraction of the question's analysed terms that a
passage contains. On a Chinese index (`--lang zh`) the character uni+bigram
analyser yields many question terms and few passages cover half of them, so
when no `tau` is set (command line, `--config` or preset) the CLI uses
`tau = 0.3` for `lexrel` on `zh` indexes and says so on stderr; an explicit
`--tau` is always respected. English indexes keep the engine default 0.5.

`--output-rule judged` (opt-in; default `accepted`) changes only the final
ranking of the iterative engine: accepted evidence first, then the judged but
rejected candidates by judge score (ties by retrieval rank), then the BM25
back-fill. The search, trace and judge calls are unchanged. The SAG2-like
engine (`--engine sag2`) ignores it.

## `iterlex eval`

```bash
iterlex eval --dataset musique|2wikimultihopqa|hotpotqa|custom [--corpus c.jsonl --queries q.jsonl]
             [--data-dir data] [--n 200] [--seed 0] [--method iter|bm25|rerank] [--rerank-depth 20]
             [--index idx_cache/] [--workers 4] [--out run.jsonl] [--summary-json s.json] [judge/budget options]
```

- `--index DIR` loads the index if `DIR/meta.json` exists, otherwise builds and
  saves it there (saves re-tokenising a benchmark corpus on every run).
- `--workers` runs questions in threads (useful for I/O-bound LLM judges).
- `--out FILE` (opt-in; nothing is written to the CWD by default) — output JSONL: one line per question with `R@k`, `AE@k`, `acc_prec`,
  `acc_rec`, `n_judged`, `rounds`, and the full `trace`.
- The printed table shows `-` where a metric is undefined (e.g. `acc_prec`
  when nothing was accepted: BM25, or a judge that rejects every candidate);
  `--summary-json` stores such values as `NaN`.
- Simulated-judge variance: e.g.
  `for s in 0 1 2 3 4; do iterlex eval ... --judge noisy --fn 0.1 --fp 0.05 --noise-seed $s --summary-json s$s.json; done`.

## `iterlex audit`

```bash
iterlex audit --index idx/ [--new incoming.jsonl] [--fpr 0.01] [--json] [--fail-on-flag] [--no-attack-module]
```

Self-audit of the index, or (with `--new`) vetting of an ingest batch against
the index. Built-in checks: prompt-injection patterns (en/zh), keyword
stuffing, exact duplicates, "bridge hub" passages. If `iterlex.attack` is
installed its `IngestScanner` (novel-term / keyword-density / rare-term /
entity-swap anomaly features calibrated to false-positive rate `--fpr`) runs
too. `--fail-on-flag` exits with status 2 when anything is flagged, for use in
ingest pipelines / CI.

## `iterlex serve` / HTTP API

```bash
iterlex serve --index idx/ [--host 127.0.0.1] [--port 8080] [judge/budget options]
```

| method | path | body | response |
|---|---|---|---|
| GET | `/health` | – | `{"status": "ok", "n_passages", "judge", "selector"}` |
| POST | `/search` | `{"question": str, "k"?: int, "gold"?: [doc_id], "text_chars"?: int}` | search result (below) |

Errors: 400 (bad JSON / missing question), 404, 413 (body > 1 MiB), 500 (judge
failure, with message). Built on `http.server.ThreadingHTTPServer`; no
authentication or TLS: bind to localhost or run behind your gateway.

Search result:

```jsonc
{
  "question": "...",
  "evidence": [{"pid": 0, "doc_id": "d01", "title": "...", "text": "...", "score": 0.9, "round": 0}],
  "ranking":  [{"pid": 0, "doc_id": "d01", "title": "...", "text": "...", "rank": 1}],
  "trace": {
    "stop_reason": "no_new_evidence", "n_judged": 9, "seconds": 5.2,
    "rounds": [{
      "round": 1,
      "query_terms": {"导演": 1.0, "林海": 1.0},       // analysed terms and their weights
      "expansion_terms": ["林海"],                      // terms not from the question
      "expanded_from": ["d01"],                         // doc ids the expansion terms were mined from
      "candidates": [{"pid": 1, "doc_id": "d02", "title": "...", "score": 0.95, "accepted": true}]
    }]
  }
}
```

## Config file

```json
{
  "judge": "openai", "model": "qwen2.5:7b", "base_url": "http://localhost:11434/v1",
  "selector": "tfidf", "m": 8,
  "engine": {"max_rounds": 4, "cands_per_round": 20, "tau": 0.5, "max_judged": 60}
}
```

Top-level keys: any long option name (`judge`, `model`, `base_url`,
`api_key_env`, `claude_backend`, `cache`, `batch_size`, `fp`, `fn`,
`sigma`, `noise_seed`, `selector`, `m`, `df_max`, `lang`, `tokenizer`, `preset`,
and the engine flags `C`, `C0`, `rounds`, `tau`, `patience`, `max_judged`,
`max_evidence`, `fill_k`, `q_weight`, `output_rule`).
`EngineConfig` field names are accepted at top level or under `"engine"`.

## Index directory format

```
idx/
  meta.json          {"format": 1, "lang", "tokenizer", "k1", "b", "N", "vocab_size"}
  passages.jsonl     {"pid", "title", "text", "meta"} per line (meta.doc_id = your id)
  tokens.json.gz     analysed tokens per passage (df statistics, selectors, audit)
  bm25/              bm25s sparse matrix (.npy, loaded with allow_pickle=False) + params/vocab JSON
```

No pickle is used, so loading an index from an untrusted location cannot execute
code. Python: `iterlex.service.save_index(index, dir)` / `load_index(dir)`.
