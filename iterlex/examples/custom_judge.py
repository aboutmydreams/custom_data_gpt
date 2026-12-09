"""Plugging in an LLM judge. Nothing is sent to a model unless you name a real backend.

    # default: a FAKE backend (keyword-overlap stand-in for an LLM, no network, no cost)
    python examples/custom_judge.py            # same as: python examples/custom_judge.py fake

    # local open model via an OpenAI-compatible server (vLLM / Ollama / llama.cpp / LM Studio)
    #   vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000          -> base_url http://localhost:8000/v1
    #   ollama pull qwen2.5:7b                                    -> base_url http://localhost:11434/v1
    python examples/custom_judge.py openai http://localhost:11434/v1 qwen2.5:7b

    # Claude via the locally authenticated `claude` CLI (paid calls), or the Anthropic SDK (ANTHROPIC_API_KEY)
    python examples/custom_judge.py claude [model]
    python examples/custom_judge.py claude-sdk [model]

The judge cache is written to a fresh temporary directory (printed at the end), never to the CWD.
"""
import json
import os
import re
import sys
import tempfile

from iterlex.judges import LLMJudge, anthropic_backend, claude_cli_backend, openai_compatible_backend
from iterlex.service import Pipeline, format_text

HERE = os.path.dirname(os.path.abspath(__file__))
USAGE = "usage: custom_judge.py [fake | openai BASE_URL MODEL | claude [MODEL] | claude-sdk [MODEL]]"


def fake_backend(prompt: str) -> str:
    """Stands in for an LLM: reads the LLMJudge prompt and answers with the JSON it
    asks for. A candidate scores by character-bigram overlap with the question, plus
    0.5 if its title is mentioned in the evidence collected so far (a crude
    "bridge" rule). Deterministic, free, no network; NOT a model of any real LLM."""
    def grams(s):
        s = re.sub(r"\W", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)}

    question = prompt.split("Question:", 1)[1].split("\n", 1)[0]
    evidence = prompt.split("Evidence already collected (may be empty):", 1)[1].split("Candidate passages:", 1)[0]
    cands = prompt.split("Candidate passages:", 1)[1].split("\n\nFor EACH candidate", 1)[0]
    scores = {}
    for m in re.finditer(r"^\[(\d+)\] ([^:：\n]*)[:：](.*)$", cands, re.M):
        title = re.sub(r"[（(].*", "", m.group(2)).strip()
        s = len(grams(m.group(2) + m.group(3)) & grams(question)) / 7
        if title and title in evidence:
            s += 0.5
        scores[m.group(1)] = round(min(1.0, s), 3)
    return json.dumps(scores)


args = sys.argv[1:]
kind = args[0] if args else "fake"
if kind == "fake":
    backend = fake_backend
elif kind == "openai":
    base_url = args[1] if len(args) > 1 else "http://localhost:8000/v1"
    model = args[2] if len(args) > 2 else "default"
    # api_key_env names an env var; unset -> no Authorization header (fine for local servers)
    backend = openai_compatible_backend(base_url, model, api_key_env="OPENAI_API_KEY")
elif kind == "claude":
    backend = claude_cli_backend(args[1] if len(args) > 1 else "haiku")
elif kind == "claude-sdk":
    backend = anthropic_backend(args[1]) if len(args) > 1 else anthropic_backend()
else:
    sys.exit(USAGE)

# A backend is just `prompt:str -> completion:str`; wrap your own client the same way.
cache_dir = tempfile.mkdtemp(prefix="iterlex_judge_cache_")
judge = LLMJudge(backend, batch_size=10, cache_path=os.path.join(cache_dir, "judge_cache.jsonl"))

pipe = Pipeline.from_jsonl(os.path.join(HERE, "zh_demo", "corpus.jsonl"), lang="zh", judge=judge,
                           config={"cands_per_round": 3, "max_rounds": 3})
print(f"backend: {kind}" + (" (keyword-overlap stand-in, no model called)" if kind == "fake" else ""))
print(format_text(pipe.search("电影《青石桥》的导演出生在哪个城市？", k=3)))
print(f"LLM calls: {judge.calls}  (cache: {cache_dir})")
