import math

import pytest

from iterlex.index import LexicalIndex
from iterlex.service import build_index, load_index, save_index


def test_search_ranks_relevant_first(index):
    hits = index.search("Zorblat Quenn director", k=3)
    assert hits[0][0] == 1
    assert all(s > 0 for _, s in hits)
    assert [s for _, s in hits] == sorted([s for _, s in hits], reverse=True)


def test_df_idf(index):
    t = index.tok("zorblat")[0]
    assert index.df[t] == 3 and index.N == 12
    assert index.df_ratio(t) == pytest.approx(3 / 12)
    assert index.idf(t) == pytest.approx(math.log(1 + (12 - 3 + 0.5) / 3.5))
    assert index.idf("neverseen") > index.idf(t)


def test_exclude_weights_and_oov(index):
    hits = index.search("Zorblat", k=5, exclude={1})
    assert 1 not in [p for p, _ in hits]
    assert index.search("qqqq zzzz") == []
    toks = index.tok("Oslo festival")
    a = index.search_tokens(toks, k=12)
    b = index.search_tokens(toks, k=12, weights={toks[1]: 3.0})
    assert a and b and {p for p, _ in a} == {p for p, _ in b}


def test_k_larger_than_corpus(index):
    assert len(index.search("film", k=1000)) <= index.N


def test_save_load_roundtrip(tmp_path, passages):
    idx = build_index(passages, "en")
    save_index(idx, str(tmp_path / "idx"))
    idx2 = load_index(str(tmp_path / "idx"))
    assert isinstance(idx2, LexicalIndex)
    real = lambda v: {k: i for k, i in v.items() if k}  # noqa: E731  (bm25s adds a '' padding token)
    assert idx2.N == idx.N and real(idx2.vocab) == real(idx.vocab) and idx2.df == idx.df
    assert idx2.passages[1].meta["doc_id"] == "a2"
    for q in ["Where was the director of Alpha Film born?", "Oslo festival", "novel university"]:
        a, b = idx.search(q, k=5), idx2.search(q, k=5)
        assert [p for p, _ in a] == [p for p, _ in b]
        assert [s for _, s in a] == pytest.approx([s for _, s in b])


def test_save_load_chinese_records_tokenizer(tmp_path, passages):
    from iterlex.data import Passage

    ps = [Passage(0, "青石桥", "林海川执导"), Passage(1, "林海川", "出生于苏州")]
    idx = build_index(ps, "zh", tokenizer="bigram")
    save_index(idx, str(tmp_path / "z"))
    idx2 = load_index(str(tmp_path / "z"))
    assert idx2.search("林海川", k=2)[0][0] in (0, 1)
    import json

    assert json.load(open(tmp_path / "z" / "meta.json"))["tokenizer"] == "zh-bigram"


def test_custom_callable_tokenizer(tmp_path, passages):
    def tok(text):
        return text.lower().split()

    idx = build_index(passages, "en", tokenizer=tok)
    assert idx.tok is tok and "zorblat" in idx.vocab and idx.search("zorblat quenn", k=1)[0][0] in (0, 1)
    save_index(idx, str(tmp_path / "c"))
    with pytest.raises(RuntimeError, match="custom"):
        load_index(str(tmp_path / "c"))
    assert load_index(str(tmp_path / "c"), tokenizer=tok).search("zorblat quenn", k=1) == idx.search("zorblat quenn", k=1)
