import json

import pytest

from iterlex.data import Dataset, load_hipporag, load_jsonl
from iterlex.service import load_corpus


def test_load_jsonl_maps_gold_ids(corpus_files):
    c, q = corpus_files
    ds = load_jsonl(c, q)
    assert len(ds.corpus) == 12 and ds.corpus[0].pid == 0
    assert ds.corpus[1].title == "Zorblat Quenn"
    assert ds.queries[0].gold == [0, 1] and ds.queries[1].gold == [3, 4]
    assert ds.queries[0].n_hops == 2 and ds.queries[0].answer == "Vexhollow"


def test_load_jsonl_optional_fields(tmp_path):
    c, q = tmp_path / "c.jsonl", tmp_path / "q.jsonl"
    c.write_text('{"text": "no id no title"}\n{"id": 7, "text": "x", "lang": "en"}\n')
    q.write_text('{"id": 1, "question": "q?", "gold": [7, 99]}\n')
    ds = load_jsonl(str(c), str(q))
    assert ds.corpus[0].title == "" and ds.corpus[1].meta == {"lang": "en"}
    assert ds.queries[0].qid == "1" and ds.queries[0].gold == [1]  # unknown id 99 dropped
    assert ds.queries[0].n_hops == 1


def test_subset_deterministic(corpus_files):
    ds = load_jsonl(*corpus_files)
    assert ds.subset(None) is ds and ds.subset(10) is ds
    a, b = ds.subset(1, seed=3), ds.subset(1, seed=3)
    assert isinstance(a, Dataset) and [x.qid for x in a.queries] == [x.qid for x in b.queries]
    assert a.corpus is ds.corpus


def test_load_corpus_keeps_doc_ids_and_alt_keys(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"id": "x1", "title": "T", "text": "hello", "src": "wiki"}\n\n'
                 '{"contents": "alt body"}\n')
    ps = load_corpus(str(p))
    assert [x.pid for x in ps] == [0, 1]
    assert ps[0].meta == {"src": "wiki", "doc_id": "x1"}
    assert ps[1].text == "alt body" and ps[1].meta["doc_id"] == 1
    assert ps[0].content == "T\nhello" and ps[1].content == "alt body"


def test_load_corpus_errors(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"title": "no text"}\n')
    with pytest.raises(ValueError, match="no text field"):
        load_corpus(str(p))
    p.write_text("{bad json\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_corpus(str(p))


def _write(d, name, obj):
    (d / name).write_text(json.dumps(obj))


def test_load_hipporag_musique_format(tmp_path):
    _write(tmp_path, "musique_corpus.json", [{"title": "A", "text": "a text"}, {"title": "B", "text": "b  text"},
                                             {"title": "C", "text": "c"}])
    _write(tmp_path, "musique.json", [
        {"id": "m1", "question": "q", "answer": "x", "answer_aliases": ["y"],
         "question_decomposition": [{}, {}],
         "paragraphs": [{"title": "A", "paragraph_text": "a text", "is_supporting": True},
                        {"title": "B", "paragraph_text": "B TEXT", "is_supporting": True},  # matched by normalised text
                        {"title": "C", "paragraph_text": "c", "is_supporting": False}]},
        {"id": "m2", "question": "q2", "answer": "z", "question_decomposition": [{}],
         "paragraphs": [{"title": "Z", "paragraph_text": "missing", "is_supporting": True}]},  # dropped: no gold
    ])
    ds = load_hipporag("musique", str(tmp_path))
    assert len(ds.queries) == 1
    q = ds.queries[0]
    assert q.gold == [0, 1] and q.n_hops == 2 and q.meta["aliases"] == ["y"]


def test_load_hipporag_2wiki_format(tmp_path):
    _write(tmp_path, "2wikimultihopqa_corpus.json", [{"title": "A", "text": "s1 s2"}, {"title": "B", "text": "t1"}])
    _write(tmp_path, "2wikimultihopqa.json", [
        {"_id": "w1", "question": "q", "answer": "a", "type": "compositional",
         "supporting_facts": [["A", 0], ["A", 1], ["B", 0]],
         "context": [["A", ["s1", "s2"]], ["B", ["other text"]]]},  # B found by title fallback
    ])
    ds = load_hipporag("2wikimultihopqa", str(tmp_path))
    q = ds.queries[0]
    assert q.gold == [0, 1] and q.n_hops == 2 and q.meta["type"] == "compositional"
