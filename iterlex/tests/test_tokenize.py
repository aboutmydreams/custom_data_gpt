from iterlex.tokenize import ChineseTokenizer, EnglishTokenizer, get_tokenizer


def test_english_stopwords_and_stemming():
    tok = EnglishTokenizer()
    assert tok.raw_terms("The Directors were born in Oslo!") == ["directors", "born", "oslo"]
    out = tok("The Directors were born in Oslo!")
    assert "the" not in out and out[0] == "director"


def test_english_no_stem():
    assert EnglishTokenizer(stem=False)("Running films") == ["running", "films"]


def test_chinese_bigram_fallback():
    tok = ChineseTokenizer(mode="bigram")
    assert tok.jieba is None
    out = tok("青石桥 Film")
    assert {"青", "石", "桥", "青石", "石桥"} <= set(out)
    assert "film" in out  # latin words go through the English analyser


def test_get_tokenizer():
    assert isinstance(get_tokenizer("en"), EnglishTokenizer)
    assert isinstance(get_tokenizer("zh"), ChineseTokenizer)
