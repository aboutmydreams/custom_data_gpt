"""Unified data model and loaders for multi-hop retrieval benchmarks.

Every dataset is converted to a list of ``Passage`` objects (the corpus) and a
list of ``Query`` objects whose ``gold`` field holds the corpus ids of the
supporting passages. Loaders currently cover the HippoRAG-format releases of
MuSiQue, 2WikiMultiHopQA and HotpotQA, and a generic JSONL format so that
private / enterprise corpora can be plugged in without code changes.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Iterable

HIPPORAG_URL = "https://raw.githubusercontent.com/OSU-NLP-Group/HippoRAG/main/reproduce/dataset/{name}.json"
DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")
#: accepted names of the passage-body field in corpus JSONL files, in order of
#: preference (shared by ``load_jsonl`` and ``service.load_corpus``).
TEXT_KEYS = ("text", "contents", "content", "body", "paragraph_text")


@dataclass
class Passage:
    pid: int
    title: str
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def content(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass
class Query:
    qid: str
    question: str
    answer: str
    gold: list[int]  # corpus ids of supporting passages
    n_hops: int
    meta: dict = field(default_factory=dict)


@dataclass
class Dataset:
    name: str
    corpus: list[Passage]
    queries: list[Query]

    def subset(self, n: int | None = None, seed: int = 0) -> "Dataset":
        if n is None or n >= len(self.queries):
            return self
        import random

        rng = random.Random(seed)
        qs = rng.sample(self.queries, n)
        return Dataset(self.name, self.corpus, qs)


def _norm(s: str) -> str:
    return " ".join(s.split()).strip().lower()


def download(data_dir: str, names: Iterable[str] = DATASETS) -> None:
    os.makedirs(data_dir, exist_ok=True)
    for n in names:
        for suffix in ("", "_corpus"):
            path = os.path.join(data_dir, f"{n}{suffix}.json")
            if not os.path.exists(path):
                urllib.request.urlretrieve(HIPPORAG_URL.format(name=n + suffix), path)


def load_hipporag(name: str, data_dir: str = "data") -> Dataset:
    """Load a HippoRAG-format benchmark (musique / 2wikimultihopqa / hotpotqa)."""
    download(data_dir, [name])
    raw_c = json.load(open(os.path.join(data_dir, f"{name}_corpus.json")))
    raw_q = json.load(open(os.path.join(data_dir, f"{name}.json")))
    corpus = [Passage(i, c["title"], c["text"]) for i, c in enumerate(raw_c)]
    by_title: dict[str, list[int]] = {}
    by_text: dict[str, int] = {}
    for p in corpus:
        by_title.setdefault(_norm(p.title), []).append(p.pid)
        by_text[_norm(p.text)] = p.pid

    queries: list[Query] = []
    for q in raw_q:
        if name == "musique":
            gold = []
            for para in q["paragraphs"]:
                if para["is_supporting"]:
                    pid = by_text.get(_norm(para["paragraph_text"]))
                    if pid is None:
                        cands = by_title.get(_norm(para["title"]), [])
                        pid = cands[0] if cands else None
                    if pid is not None:
                        gold.append(pid)
            n_hops = len(q["question_decomposition"])
            queries.append(Query(q["id"], q["question"], q["answer"], sorted(set(gold)), n_hops,
                                 {"aliases": q.get("answer_aliases", [])}))
        else:
            sup_titles = []
            for t, _ in q["supporting_facts"]:
                if t not in sup_titles:
                    sup_titles.append(t)
            ctx = {t: " ".join(s) for t, s in q["context"]}
            gold = []
            for t in sup_titles:
                pid = by_text.get(_norm(ctx.get(t, "")))
                if pid is None:
                    cands = by_title.get(_norm(t), [])
                    pid = cands[0] if cands else None
                if pid is not None:
                    gold.append(pid)
            queries.append(Query(q["_id"], q["question"], q["answer"], sorted(set(gold)),
                                 len(sup_titles), {"type": q.get("type")}))
    return Dataset(name, corpus, [q for q in queries if q.gold])


def load_jsonl(corpus_path: str, queries_path: str, name: str = "custom") -> Dataset:
    """Generic format.

    corpus.jsonl : {"id": int|str, "title": str, "text": str, ...meta}
    queries.jsonl: {"id": str, "question": str, "answer": str, "gold": [ids], "n_hops": int}
    ``gold`` / ``answer`` / ``n_hops`` are optional (needed only for evaluation).
    The corpus schema is the one of ``service.load_corpus`` (``iterlex
    index/search``): the body may also be called ``contents``/``content``/
    ``body``/``paragraph_text`` (``TEXT_KEYS``), ``title`` may be missing or
    null, and blank lines are skipped.
    """
    corpus, id_map = [], {}
    with open(corpus_path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            key = next((k for k in TEXT_KEYS if k in d), None)
            if key is None:
                raise ValueError(f"{corpus_path}:{ln}: no text field (expected one of {TEXT_KEYS})")
            i = len(corpus)
            id_map[d.get("id", i)] = i
            meta = {k: v for k, v in d.items() if k not in ("id", "title", key)}
            corpus.append(Passage(i, d.get("title", "") or "", str(d[key]), meta))
    queries = []
    for line in open(queries_path, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        gold = [id_map[g] for g in d.get("gold", []) if g in id_map]
        queries.append(Query(str(d["id"]), d["question"], d.get("answer", ""), gold,
                             d.get("n_hops", len(gold))))
    return Dataset(name, corpus, queries)


def load(name: str, data_dir: str = "data") -> Dataset:
    if name in DATASETS:
        return load_hipporag(name, data_dir)
    raise ValueError(f"unknown dataset {name}; use load_jsonl for custom corpora")
