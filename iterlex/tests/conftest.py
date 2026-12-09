"""Shared fixtures: a tiny synthetic 2-hop English corpus (no network, no LLM)."""
import json
import os
import sys

import pytest

from iterlex.data import Passage, Query

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZH_DEMO = os.path.join(ROOT, "examples", "zh_demo")

DOCS = [
    ("a1", "Alpha Film", "Alpha Film is a 1999 drama movie directed by Zorblat Quenn and produced in Norway."),
    ("a2", "Zorblat Quenn", "Zorblat Quenn is a film director who was born in the city of Vexhollow."),
    ("a3", "Vexhollow", "Vexhollow is a coastal city known for its harbour and its annual Zorblat festival."),
    ("b1", "Beta Novel", "Beta Novel is a book written by Marla Ostrin, published in 2004."),
    ("b2", "Marla Ostrin", "Marla Ostrin is a novelist who studied at Tremont University."),
    ("c1", "Gamma Film", "Gamma Film is a movie directed by Peder Lusk, a director born in Oslo."),
    ("c2", "Peder Lusk", "Peder Lusk is a director whose films were shown at the Oslo festival."),
    ("d1", "Directors", "A film director controls a film's artistic aspects. Many directors were born in big cities."),
    ("d2", "Drama", "Drama is a film genre. Many drama movies were produced in Norway and Sweden."),
    ("d3", "Harbour", "A harbour is a sheltered body of water where ships can be docked."),
    ("d4", "Tremont", "Tremont is a small town with a public library and a train station."),
    ("d5", "Oslo", "Oslo is the capital city of Norway, home to many festivals and film studios."),
]

QUESTIONS = [
    {"id": "q1", "question": "Where was the director of Alpha Film born?", "answer": "Vexhollow",
     "gold": ["a1", "a2"], "n_hops": 2},
    {"id": "q2", "question": "Which university did the author of Beta Novel attend?", "answer": "Tremont University",
     "gold": ["b1", "b2"], "n_hops": 2},
]


@pytest.fixture
def passages():
    return [Passage(i, t, x, {"doc_id": d}) for i, (d, t, x) in enumerate(DOCS)]


@pytest.fixture
def corpus_files(tmp_path):
    c, q = tmp_path / "corpus.jsonl", tmp_path / "queries.jsonl"
    c.write_text("".join(json.dumps({"id": d, "title": t, "text": x}) + "\n" for d, t, x in DOCS))
    q.write_text("".join(json.dumps(x) + "\n" for x in QUESTIONS))
    return str(c), str(q)


@pytest.fixture
def index(passages):
    from iterlex.index import LexicalIndex

    return LexicalIndex(passages, lang="en")


@pytest.fixture
def q1():
    return Query("q1", QUESTIONS[0]["question"], "Vexhollow", [0, 1], 2)


@pytest.fixture
def cli_env():
    env = dict(os.environ)
    src = os.path.join(ROOT, "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return env


@pytest.fixture
def py():
    return sys.executable
