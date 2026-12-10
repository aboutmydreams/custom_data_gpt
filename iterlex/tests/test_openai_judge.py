"""OpenAI-compatible (Zhipu GLM) judge backend: retries, key pool, parsing, caching, no key leakage.
All HTTP is mocked (``opener``); no network."""
import json
import threading
import time

import pytest

from iterlex.data import Passage, Query
from iterlex.llm_judges import NECESSITY_PROMPT, build_prompt, cache_key
from iterlex.openai_judge import (JudgeAPIError, KeyPool, OpenAICompatJudge, classify_response, final_text,
                                  keys_from_env, openai_compat_json_backend)

K1, K2 = "sk-secret-AAAA1111bbbb", "sk-secret-CCCC2222dddd"
EV = [Passage(90, "Flynn Rider", "voiced by Zachary Levi")]
CANDS = [Passage(i, f"T{i}", f"text {i}") for i in range(3)]
Q = Query("q", "Where was the voice of Flynn Rider born?", "", [91], 2)


def ok_body(content, usage=None, reasoning=None):
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}],
                       "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20}}).encode()


SCORES = json.dumps({"1": 0.9, "2": 0.1, "3": 0.6})


class Fake:
    """Scripted opener: each item is (status, body) or an exception instance; records key used."""

    def __init__(self, script, delay=0.0):
        self.script, self.delay, self.keys, self.bodies = list(script), delay, [], []
        self.lock = threading.Lock()
        self.active, self.max_active_per_key = {}, {}

    def __call__(self, url, data, headers, timeout):
        key = headers["Authorization"].split()[-1]
        with self.lock:
            self.keys.append(key)
            self.bodies.append(json.loads(data))
            self.active[key] = self.active.get(key, 0) + 1
            self.max_active_per_key[key] = max(self.max_active_per_key.get(key, 0), self.active[key])
            item = self.script.pop(0) if self.script else (200, ok_body(SCORES))
        try:
            if self.delay:
                time.sleep(self.delay)
            if isinstance(item, Exception):
                raise item
            return item[0], (item[2] if len(item) > 2 else {}), item[1]
        finally:
            with self.lock:
                self.active[key] -= 1


def be(fake, keys=(K1,), **kw):
    kw.setdefault("backoff_base", 0.001)
    kw.setdefault("sleep", lambda s: None)
    return openai_compat_json_backend(keys=list(keys), opener=fake, **kw)


def test_request_shape_and_parse():
    f = Fake([(200, ok_body("<think>hmm</think>" + SCORES,
                            {"prompt_tokens": 7, "completion_tokens": 9,
                             "completion_tokens_details": {"reasoning_tokens": 4}}, reasoning="long thoughts"))])
    r = be(f, temperature=0.3)("PROMPT")
    assert r["text"] == SCORES and (r["in_tok"], r["out_tok"], r["reasoning_tok"]) == (7, 9, 4)
    b = f.bodies[0]
    assert b["model"] == "glm-4.7-flash" and b["temperature"] == 0.3
    assert b["thinking"] == {"type": "disabled"}
    assert b["messages"][0]["role"] == "system" and b["messages"][1] == {"role": "user", "content": "PROMPT"}
    assert r["key"] == "key1" and r["attempts"] == 1 and r["cost"] == 0.0


def test_429_then_success_with_ledger():
    led = []
    f = Fake([(429, b'{"error":{"code":"1302","message":"too many concurrent"}}'), (200, ok_body(SCORES))])
    r = be(f, ledger=led.append)("p")
    assert r["text"] == SCORES and r["attempts"] == 2
    assert [x["ok"] for x in led] == [False, True] and led[0]["code"] == "1302" and led[0]["rate_limited"]
    assert all("key" in x and x["key"].startswith("key") for x in led)


@pytest.mark.parametrize("item", [(500, b"oops"), (503, b""), (200, b'{"error":{"code":"1305","message":"busy"}}'),
                                  (200, b"not json"), TimeoutError("timed out"), ConnectionResetError("reset")])
def test_retryable_failures(item):
    slept = []
    f = Fake([item, (200, ok_body(SCORES))])
    r = be(f, sleep=slept.append)("p")
    assert r["attempts"] == 2


def test_non_retryable_400_raises_without_retry():
    f = Fake([(400, b'{"error":{"code":"1214","message":"bad param"}}')])
    with pytest.raises(JudgeAPIError) as e:
        be(f)("p")
    assert len(f.keys) == 1 and "1214" in str(e.value)


def test_gives_up_after_max_attempts():
    f = Fake([(500, b"x")] * 5)
    with pytest.raises(JudgeAPIError, match="gave up after 3"):
        be(f, max_attempts=3)("p")


def test_rate_limited_key_rotates_to_other_key():
    f = Fake([(429, b'{"error":{"code":"1302","message":"slow down"}}'), (200, ok_body(SCORES))])
    r = be(f, keys=(K1, K2), backoff_base=5.0)("p")  # key1 cools down for up to 5 s ...
    assert f.keys == [K1, K2] and r["key"] == "key2"   # ... so the retry takes key2 at once


def test_dead_key_retired():
    f = Fake([(401, b'{"error":{"code":"1001","message":"bad token"}}'), (200, ok_body(SCORES)),
              (200, ok_body(SCORES))])
    call = be(f, keys=(K1, K2))
    call("p"), call("p")
    assert f.keys == [K1, K2, K2] and len(call.pool) == 1


def test_all_keys_dead_raises():
    f = Fake([(200, b'{"error":{"code":"1113","message":"insufficient balance"}}')] * 3)
    with pytest.raises(JudgeAPIError, match="out of quota"):
        be(f, keys=(K1, K2))("p")


def test_one_request_in_flight_per_key():
    f = Fake([], delay=0.02)
    call = be(f, keys=(K1, K2))
    ts = [threading.Thread(target=call, args=("p",)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(f.keys) == 8 and set(f.max_active_per_key.values()) == {1} and set(f.keys) == {K1, K2}


def test_no_key_leakage_in_errors_and_repr():
    body = json.dumps({"error": {"code": "1214", "message": f"bad key {K1} / Bearer {K1}"}}).encode()
    f = Fake([(400, body)])
    call = be(f)
    with pytest.raises(JudgeAPIError) as e:
        call("p")
    assert K1 not in str(e.value) and "key1" in str(e.value)
    assert K1 not in repr(call.pool) and K1 not in json.dumps(call.config)
    led = []
    f2 = Fake([ConnectionError(f"proxy said {K1}"), (200, ok_body(SCORES))])
    be(f2, ledger=led.append)("p")
    assert K1 not in json.dumps(led)


def test_keys_from_env_and_empty_pool():
    assert keys_from_env(environ={"ZHIPU_API_KEYS": f"{K1}, {K2},{K1}"}) == [K1, K2]
    assert keys_from_env(environ={"ZHIPU_API_KEY": K1}) == [K1]
    assert keys_from_env(environ={"ZHIPU_API_KEYS": " ", "ZHIPU_API_KEY": K2}) == [K2]
    with pytest.raises(ValueError, match="ZHIPU_API_KEYS"):
        KeyPool([])


def test_classify_and_final_text():
    assert classify_response(200, {}, ok_body("x"))[1] is None
    e = classify_response(429, {"Retry-After": "3"}, b"")[1]
    assert e.rate_limited and e.retry_after == 3.0
    assert classify_response(200, {}, b'{"error":{"code":"1301","message":"filtered"}}')[1].retryable is False
    assert final_text({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}) == "ab"
    assert final_text({"content": "thinking...</think>{\"1\": 1}"}) == '{"1": 1}'


def test_judge_parse_failure_retried_not_cached_and_cache_namespaced(tmp_path):
    path = str(tmp_path / "glm_cache.jsonl")
    f = Fake([(200, ok_body("I cannot decide")), (200, ok_body("still no json")), (200, ok_body("nope"))])
    j = OpenAICompatJudge(NECESSITY_PROMPT, True, keys=[K1], opener=f, cache_path=path,
                          backend_kw={"backoff_base": 0.001})
    assert j(Q.question, EV, CANDS, Q) == [0.0] * 3 and j.failures == 1 and j.attempts == 3
    assert not (tmp_path / "glm_cache.jsonl").exists()  # failures never cached
    f.script = [(200, ok_body("```json\n" + SCORES + "\n```"))]
    assert j(Q.question, EV, CANDS, Q) == [0.9, 0.1, 0.6] and j.new_calls == 1
    line = json.loads(open(path).readline())
    prompt = build_prompt(NECESSITY_PROMPT, Q.question, EV, CANDS, 600, False)
    assert "[E1] Flynn Rider" in prompt
    assert line["model"] == "glm-4.7-flash" and line["k"] == cache_key(prompt, False, True, "glm-4.7-flash")
    # replay from the cache file: no HTTP call; ledger-style lines in the same file are ignored
    with open(path, "a") as fh:
        fh.write(json.dumps({"type": "call", "key": "key1", "ok": True}) + "\n")
    f2 = Fake([])
    j2 = OpenAICompatJudge(NECESSITY_PROMPT, True, keys=[K1], opener=f2, cache_path=path)
    assert j2(Q.question, EV, CANDS, Q) == [0.9, 0.1, 0.6] and f2.keys == []
    assert j2.judge_prompt(prompt, 3, True) == [0.9, 0.1, 0.6] and f2.keys == []


def test_haiku_cache_rejected_for_glm_judge(tmp_path):
    from iterlex.llm_judges import CacheModelMismatch
    path = tmp_path / "cache_haiku_necessity.jsonl"
    path.write_text(json.dumps({"k": "x", "v": {"scores": [1.0]}}) + "\n")
    with pytest.raises(CacheModelMismatch):
        OpenAICompatJudge(keys=[K1], opener=Fake([]), cache_path=str(path))
