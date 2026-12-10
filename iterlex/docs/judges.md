# Writing and plugging in a judge

## Interface

```python
def judge(question: str, evidence: list[Passage], candidates: list[Passage],
          query: Query | None = None) -> list[float]: ...
```

- `evidence`: passages accepted so far for this question (empty in round 0).
  Conditioning on it is what lets a judge accept a *bridge* passage that is
  irrelevant to the question on its own but completes the chain.
- `candidates`: up to `C` new passages (never re-judged within a question).
- Return one score in [0, 1] per candidate: P(necessary evidence). Candidates
  with score ≥ `tau` are accepted; only accepted passages feed expansion.
- `query` carries gold labels in evaluation (used by oracle judges only).
- Optional attributes: `name` (shown in logs / `/health`), `calls` (printed by
  `iterlex eval`).

Pass any such callable as `Pipeline(..., judge=my_judge)`.

### Example: a cross-encoder judge

```python
from sentence_transformers import CrossEncoder   # not a dependency of iterlex
ce = CrossEncoder("BAAI/bge-reranker-v2-m3")

def ce_judge(question, evidence, candidates, query=None):
    ctx = " ".join(e.text for e in evidence[-3:])       # condition on recent evidence
    pairs = [(f"{question} {ctx}", c.content) for c in candidates]
    import math
    return [1 / (1 + math.exp(-s)) for s in ce.predict(pairs)]
```

Note that a relevance model scores *relevance to the question*, not *necessity
given the evidence*; expect it to accept topic-similar distractors (like the
`lexrel` baseline) unless you condition it on the evidence.

## LLM judges

`LLMJudge(backend, batch_size=10, max_chars=600, cache_path=None, retries=2, legacy_numbering=False)`

- Builds one prompt per batch of `batch_size` candidates (question, accepted
  evidence, numbered candidates truncated to `max_chars`) and asks for a JSON
  object `{"1": p1, "2": p2, ...}` (`iterlex.judges.JUDGE_PROMPT`).
- Evidence passages are labelled `[E1], [E2], ...` and candidates `[1] .. [n]`
  (the JSON keys). Before this was fixed both lists were numbered `[1], [2], ...`;
  the judge then sometimes scored candidate *i* as if it were evidence passage *i*,
  producing confident false positives at candidate positions <= the number of
  evidence passages. This prompt-numbering pitfall is easy to reintroduce in a
  custom judge prompt: give evidence and candidates disjoint labels. `legacy_numbering=True`
  reproduces the old prompt byte-for-byte so that old caches still replay; the
  cache key of a fixed-numbering prompt with evidence is tagged with the
  numbering mode, so legacy entries are never served for it.
- Parsing is tolerant (code fences, keys like `"[1]"`, `"C1"`, `"cand 3"`);
  keys naming evidence (`"E1"`) are ignored (legacy mode: all non-digits are
  stripped, so `"E2"` maps to candidate 2); unparseable output → score 0 for
  that batch.
- Backend exceptions are retried `retries` times; if all fail, the batch scores
  0, `judge.last_error` is set, and **the failure is not cached**.
- `cache_path`: append-only JSONL keyed by the SHA-1 of the prompt; reused
  across runs (identical prompts are never paid twice).
- `judge.calls` counts backend calls made (cache hits excluded).

### Backends (`prompt: str -> completion: str`)

| function | for | notes |
|---|---|---|
| `claude_cli_backend(model="haiku")` | the locally authenticated `claude` CLI | no API key handling in your code |
| `anthropic_backend(model=..., max_tokens=512)` | Anthropic SDK | `pip install anthropic`, `ANTHROPIC_API_KEY` |
| `openai_compatible_backend(base_url, model, api_key_env="OPENAI_API_KEY", max_tokens=512, temperature=0.0, timeout=180, extra_body=None)` | vLLM, Ollama, llama.cpp server, LM Studio, SGLang, TGI, OpenAI | stdlib `urllib`; strips `<think>…</think>` |

Typical local endpoints:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000         # base_url http://localhost:8000/v1, model Qwen/Qwen2.5-7B-Instruct
ollama pull qwen2.5:7b                                   # base_url http://localhost:11434/v1, model qwen2.5:7b
```

For Qwen3-style reasoning models you can disable thinking via
`extra_body={"chat_template_kwargs": {"enable_thinking": False}}` (vLLM) to cut
latency; `<think>` blocks are stripped either way.

Any other client works the same way:

```python
def my_backend(prompt: str) -> str:
    return my_client.complete(prompt)          # your gateway, retries, auth, logging
judge = LLMJudge(my_backend, cache_path="cache.jsonl")
```

### Hosted OpenAI-compatible APIs with several keys (`iterlex.openai_judge`)

For rate-limited hosted endpoints (e.g. Zhipu `glm-4.7-flash`) use `OpenAICompatJudge`, a
`TrackedLLMJudge` (same prompts, `[E1]..` evidence labels, parsing, retries and model-namespaced
cache as the Claude judges) over a stdlib-only backend with a key pool:

```python
from iterlex.openai_judge import OpenAICompatJudge   # default URL: Zhipu open.bigmodel.cn v4

judge = OpenAICompatJudge(model="glm-4.7-flash", temperature=0.0, batch_size=10,
                          cache_path="cache_glm.jsonl")      # keys: ZHIPU_API_KEYS or ZHIPU_API_KEY
```

```bash
export ZHIPU_API_KEYS="key_a,key_b"     # in your shell only; never commit keys
```

- one request in flight per key (`KeyPool`); run one worker thread per key for full throughput;
- exponential backoff with full jitter on HTTP 429 / 5xx / timeouts and rate-limit bodies
  (Zhipu `1302`/`1303`/`1305`); a rate-limited key cools down and the retry rotates to the next
  free key; invalid / out-of-quota keys (401/403, `1113`, `1304`) are retired;
- `thinking="disabled"` (default) sends `{"thinking": {"type": "disabled"}}`; only the final
  `message.content` is parsed;
- keys never appear in logs, exceptions or `repr`; `ledger=callable` receives one record per
  HTTP attempt (key label, status, latency, `usage` tokens);
- any other OpenAI-compatible server: `OpenAICompatJudge(url="http://localhost:8000/v1/chat/completions",
  model=..., keys=["unused"], thinking=None)`.

## Choosing tau and validating a judge

1. Label 50–200 questions with gold passages (`queries.jsonl`).
2. `iterlex eval --dataset custom ... --judge oracle` gives the retrieval
   ceiling for your corpus and budget.
3. Run your judge; compare `AE@5` and `acc_prec`. Low `acc_prec` (accepting
   distractors) → raise `tau` or improve the prompt; low recall with high
   precision → lower `tau` or raise `C`.
4. `--judge noisy --fp X --fn Y` simulates judges of a given quality, which helps
   decide whether a bigger model is worth its cost. Add `--sigma S` for Gaussian
   score noise and repeat over several `--noise-seed` values to report variance.
   (`lexrel` on a Chinese index defaults to `tau` 0.3 in the CLI; see `cli.md`.)
