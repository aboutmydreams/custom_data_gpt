# Changelog

All notable changes to iterlex. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Pre-release items (before the first public release)
- **Choose and add an OSI-approved licence** (decision of the authors; no licence
  is granted until then).
- Fill in authors, repository URLs and the archival DOI (e.g. Zenodo) in
  `pyproject.toml` and `CITATION.cff`; publish 0.1.x on PyPI.

### Added
- `iterlex.openai_judge`: `OpenAICompatJudge` / `openai_compat_json_backend` for hosted
  OpenAI-compatible APIs (default Zhipu `glm-4.7-flash`): stdlib HTTP, multi-key `KeyPool` with one
  in-flight request per key, exponential backoff with jitter on 429 / 5xx / timeouts / rate-limit
  bodies, key rotation and retirement, thinking disabled by default, keys never logged; same
  prompts, parsing and model-namespaced cache as the Claude judges. `TrackedLLMJudge.judge_prompt`
  scores a pre-built batch prompt; cache files may contain non-cache lines (skipped on load).
- CLI: `--sigma` and `--noise-seed` for the noisy oracle judge (also `"sigma"` /
  `"noise_seed"` in `--config`), so simulated-judge runs can be repeated over
  several noise seeds.
- CLI: `--output-rule accepted|judged` exposes the opt-in
  `EngineConfig.output_rule` (rank judged-but-rejected candidates by judge score
  before the BM25 back-fill; default unchanged).

### Fixed
- CLI: `--judge lexrel` on a Chinese index accepted nothing with the engine
  default `tau` 0.5; when no `tau` is set the CLI now uses 0.3 for `lexrel` on
  `zh` indexes (the value used by the Chinese demo and tests) and says so on stderr.
- CLI: "(1 candidates rejected)" in the text trace; `iterlex eval` tables print
  `-` instead of `nan` for undefined values (e.g. `acc_prec` with no acceptances).
- CLI: `--judge noisy` crashed in `iterlex search` and `iterlex eval`
  (`--fn` shared its argparse attribute with the sub-command dispatch). The
  option is now stored as `fn_rate`; `--fn` and the `"fn"` config key are
  unchanged.
- CLI: `--judge oracle|noisy` without `--gold` (or with ids that are not in the
  index) silently rejected every candidate; `iterlex search` now exits with an
  error, warns about unmatched ids, and warns when `--gold` is given to a judge
  that ignores it. `iterlex serve` warns that requests must carry `"gold"`.

### Changed
- CLI: `iterlex eval` writes per-query JSONL only when `--out FILE` is given
  (it used to write `iterlex_eval_<dataset>_<method>_<judge>.jsonl` into the CWD).
- `examples/custom_judge.py` uses a fake (keyword-overlap) backend unless a real
  backend is named explicitly, and writes its judge cache to a temporary
  directory instead of the CWD.
- README/README_ZH preset numbers now use the plain oracle (reproducible with
  `iterlex eval ... --judge oracle --preset ...`); `PRESETS` metadata updated to match.

### Added
- CLI tests for every judge (`none`, `lexrel`, `oracle`, `noisy`, and the
  `claude` CLI / SDK and `openai` judges against fakes) and every preset.
- CI workflow (lint + tests, Python 3.10–3.13), `CONTRIBUTING.md`,
  `CITATION.cff`, project metadata in `pyproject.toml`.

## [0.1.0] - 2026-12

First version.

### Fixed
- `Sag2Retriever` bypassed `ExcludingIndex`; candidate-time permission
  filtering now holds for all engines.
- `explain()` reported no source passages for expansion terms reused on
  patience (paging) rounds.
- `iterlex eval --dataset custom` accepted only a `text` field.
- `LLMJudge` cached unparseable replies as all-zero scores; it now retries and
  never caches a failure.
- The ingest scanner's keyword-density feature used English stop words for
  every corpus.
