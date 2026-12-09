# Contributing to iterlex

Thanks for helping. Bug reports, judges, selectors, loaders and documentation
fixes are all welcome.

## Set-up

```bash
pip install -e ".[dev]"          # from the iterlex/ directory; add [zh] for jieba
python -m pytest -q              # must pass; no network, no LLM calls
ruff check src tests examples    # pyflakes rules + syntax errors (also run in CI)
```

## Ground rules

- **Default behaviour is frozen.** A change must not alter the output of the
  library defaults (`Pipeline(...)`, the engines' default `EngineConfig`, the
  presets) unless the change is a bug fix recorded in `CHANGELOG.md`. New
  behaviour goes behind an opt-in option, as in `engine.py`.
- **Tests never call a real model.** Test LLM judges with a fake backend (a
  callable `prompt -> str`), a fake `claude` executable on `PATH`, or a local
  HTTP server; see `tests/test_cli_judges.py`.
- **Every CLI option needs a CLI test** (`tests/test_cli*.py`), not only a
  Python-API test: the CLI merges options from three sources.
- Keep the core dependency-free beyond `bm25s`, `numpy` and `PyStemmer`;
  optional integrations go into extras.
- Keep benchmark or study scripts out of `src/`: the package holds reusable
  library code only. Use `iterlex eval` or the Python API from your own scripts.
- Record user-visible changes under "Unreleased" in `CHANGELOG.md`.

## Reporting bugs

Please include the command or code, `iterlex --version`, the Python version,
and, for retrieval issues, the `--json` trace of one question. For suspected
security issues in the poisoning/permission code paths, contact the maintainers
privately rather than opening a public issue.

## Licence of contributions

The project licence has not been chosen yet (see README, "License"). Until it
is, please do not submit code you cannot license under a standard OSI-approved
licence.
