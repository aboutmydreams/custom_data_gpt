"""Chinese end-to-end on examples/zh_demo with the char-bigram fallback tokenizer
(works without jieba)."""
import json
import os

from conftest import ZH_DEMO

from iterlex.data import load_jsonl
from iterlex.metrics import per_query
from iterlex.service import Pipeline

CORPUS = os.path.join(ZH_DEMO, "corpus.jsonl")


def test_zh_demo_two_hop_bigram():
    pipe = Pipeline.from_jsonl(CORPUS, lang="zh", tokenizer="bigram", judge="oracle",
                               config={"cands_per_round": 3})
    res = pipe.search("电影《青石桥》的导演出生在哪个城市？", gold=["d01", "d02"])
    ev = [(e["doc_id"], e["round"]) for e in res["evidence"]]
    assert ev == [("d01", 0), ("d02", 1)]  # director passage only reachable through expansion
    assert res["trace"]["rounds"][1]["expanded_from"] == ["d01"]
    none = Pipeline(pipe.index, judge="none").search("电影《青石桥》的导演出生在哪个城市？", k=3)
    assert "d02" not in [r["doc_id"] for r in none["ranking"]]


def test_zh_demo_eval_all_queries():
    ds = load_jsonl(CORPUS, os.path.join(ZH_DEMO, "queries.jsonl"))
    pipe = Pipeline.from_passages(ds.corpus, lang="zh", tokenizer="bigram", judge="oracle",
                                  config={"cands_per_round": 3})
    for q in ds.queries:
        assert per_query(q, pipe.engine.run(q))["AE@5"] == 1.0


def test_zh_lexrel_uses_index_tokenizer():
    pipe = Pipeline.from_jsonl(CORPUS, lang="zh", tokenizer="bigram", judge="lexrel",
                               config={"cands_per_round": 3, "tau": 0.3})
    res = pipe.search("小说《海上明月》的作者毕业于哪所大学？")
    assert res["evidence"] and res["evidence"][0]["doc_id"] == "d13"
    json.dumps(res, ensure_ascii=False)
