"""Tokenizers. English: lowercase + stopwords + Snowball stemming.
Chinese: jieba when installed, otherwise character unigrams+bigrams (a robust
segmentation-free fallback; segmentation choice materially affects BM25)."""
from __future__ import annotations

import re

EN_STOP = set("""a an and are as at be been but by can could did do does for from had has have he her
his how i if in into is it its me my no not of on or our she so than that the their them then there
these they this those to was we were what when where which while who whom whose why will with would
you your yes about after also all any before both each few more most other over same some such only
own very s t just don should now did doing being between through during above below up down out off
again further once here""".split())

#: A small list of high-frequency Chinese function characters, used for
#: stopword-ratio statistics (``attack.IngestScanner``); the Chinese tokenizer
#: itself does not remove them.
ZH_STOP = set("的了是在和与及或也就都而着把被让给对从向于以之其这那个们为所吗呢吧啊么并且")

_WORD = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[一-鿿]")


class EnglishTokenizer:
    lang = "en"

    def __init__(self, stem: bool = True, stopwords: set[str] | None = EN_STOP):
        self.stop = stopwords or set()
        self._stemmer = None
        if stem:
            try:
                import Stemmer

                self._stemmer = Stemmer.Stemmer("english")
            except ImportError:  # pragma: no cover
                pass

    def raw_terms(self, text: str) -> list[str]:
        """Surface words (unstemmed, stopwords removed) — used for term selection."""
        return [w for w in _WORD.findall(text.lower()) if w not in self.stop and len(w) > 1]

    def __call__(self, text: str) -> list[str]:
        toks = self.raw_terms(text)
        if self._stemmer is not None:
            toks = self._stemmer.stemWords(toks)
        return toks


class ChineseTokenizer:
    lang = "zh"

    def __init__(self, mode: str = "auto"):
        self.jieba = None
        if mode in ("auto", "jieba"):
            try:
                import jieba

                jieba.setLogLevel(60)
                self.jieba = jieba
            except ImportError:
                if mode == "jieba":
                    raise
        self.en = EnglishTokenizer()

    def raw_terms(self, text: str) -> list[str]:
        return self(text)

    def __call__(self, text: str) -> list[str]:
        if self.jieba is not None:
            out = []
            for w in self.jieba.lcut_for_search(text):
                w = w.strip().lower()
                if w and (_CJK.search(w) or (len(w) > 1 and w not in EN_STOP)):
                    out.append(w)
            return out
        out = self.en(re.sub(r"[一-鿿]", " ", text))
        chars = _CJK.findall(text)
        out += chars + [a + b for a, b in zip(chars, chars[1:])]
        return out


def stopwords_for(lang: str | None) -> set[str]:
    """Stopword set for statistics on raw text: ``EN_STOP`` for English (and
    unknown languages), ``ZH_STOP | EN_STOP`` for Chinese (characters + the
    English words that appear in mixed text)."""
    return ZH_STOP | EN_STOP if lang == "zh" else EN_STOP


def get_tokenizer(lang: str = "en"):
    return ChineseTokenizer() if lang == "zh" else EnglishTokenizer()
