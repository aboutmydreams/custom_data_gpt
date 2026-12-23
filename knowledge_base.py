"""Opt-in local knowledge base. No model, credentials or network at import time."""
import hashlib
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_CJK = r"\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff"
_WORDS = re.compile(rf"[{_CJK}]+|[^\W_{_CJK}]+", re.UNICODE)
_CJK_START = re.compile(rf"[{_CJK}]")
SCHEMA = "1"
CHUNK = 1000
OVERLAP = 120


def _terms(text):
    for match in _WORDS.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match.group()
        if _CJK_START.match(word):
            yield from word
            yield from (word[i:i+2] for i in range(len(word)-1))
        else:
            yield word


def _vector_batch(values, count, expected_dim=0):
    import numpy as np

    matrix = np.asarray(values, dtype="<f4")
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] < 1:
        raise ValueError("embed(texts) must return one equal-length vector per text")
    if expected_dim and matrix.shape[1] != expected_dim:
        raise ValueError("embedding dimension changed; use the original embedding model")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("embeddings must be finite and non-zero")
    return matrix / norms


@dataclass(frozen=True)
class Hit:
    source: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple  # source N is cited as [N]; retrieved evidence, not a correctness verdict


class KnowledgeBase:
    """One local SQLite database and one connection per worker/thread."""

    def __init__(self, database, *, embed=None, embedding_id=None):
        if (embed is None) != (embedding_id is None) or embedding_id == "":
            raise ValueError("specify both embed and a stable, non-empty embedding_id")
        self.embed = embed
        self.db = sqlite3.connect(database, timeout=15)
        self._vector_cache = None
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            with self.db:
                self.db.executescript("""
                    CREATE TABLE IF NOT EXISTS config(k TEXT PRIMARY KEY, v TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS docs(source TEXT PRIMARY KEY, digest TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS chunks(
                        id INTEGER PRIMARY KEY, source TEXT NOT NULL REFERENCES docs(source),
                        start INTEGER NOT NULL, text TEXT NOT NULL, vec BLOB);
                    CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source);
                    CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(tokens);
                """)
                for key, val in (("schema", SCHEMA), ("model", embedding_id or ""),
                                 ("revision", "0"), ("dim", "0")):
                    self.db.execute("INSERT OR IGNORE INTO config VALUES(?,?)", (key, val))
                if self._setting("schema") != SCHEMA or self._setting("model") != (embedding_id or ""):
                    raise ValueError("index schema or embedding_id mismatch; use a separate database")
        except BaseException:
            self.db.close()
            raise

    def _setting(self, key):
        return self.db.execute("SELECT v FROM config WHERE k=?", (key,)).fetchone()[0]

    def close(self):
        self._vector_cache = None
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _erase_chunks(self, source):
        self.db.execute("DELETE FROM terms WHERE rowid IN (SELECT id FROM chunks WHERE source=?)", (source,))
        self.db.execute("DELETE FROM chunks WHERE source=?", (source,))

    def _changed(self):
        self.db.execute("UPDATE config SET v=CAST(v AS INTEGER)+1 WHERE k='revision'")
        self._vector_cache = None

    def _digest(self, source):
        row = self.db.execute("SELECT digest FROM docs WHERE source=?", (source,)).fetchone()
        return row and row[0]

    def upsert(self, source, text):
        """Insert/replace one source atomically. Return False for identical content."""
        if not isinstance(source, str) or not source.strip() or not isinstance(text, str):
            raise ValueError("source must be a nonempty ID and text must be str")
        digest = hashlib.sha256(text.encode()).hexdigest()
        if self._digest(source) == digest:
            return False
        rows = []
        for start in range(0, len(text), CHUNK - OVERLAP):
            chunk = text[start:start+CHUNK]
            if chunk.strip():
                rows.append((start, chunk))
            if start + CHUNK >= len(text):
                break
        # Embed before taking the write lock: a slow provider must not block other connections.
        vectors, dim = [None] * len(rows), 0
        if self.embed:
            vectors = []
            for i in range(0, len(rows), 32):
                batch = [chunk for _, chunk in rows[i:i+32]]
                matrix = _vector_batch(self.embed(batch), len(batch), dim or int(self._setting("dim")))
                dim = matrix.shape[1]
                vectors.extend(row.tobytes() for row in matrix)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self._digest(source) == digest:  # another writer finished first
                return False
            stored_dim = int(self._setting("dim"))
            if dim and stored_dim and dim != stored_dim:
                raise ValueError("embedding dimension changed; use the original embedding model")
            self._erase_chunks(source)
            self.db.execute("INSERT INTO docs VALUES(?,?) ON CONFLICT(source) DO UPDATE SET digest=excluded.digest",
                            (source, digest))
            for (start, chunk), vec in zip(rows, vectors):
                cur = self.db.execute("INSERT INTO chunks(source,start,text,vec) VALUES(?,?,?,?)",
                                      (source, start, chunk, vec))
                tokens = " ".join(_terms(source + " " + chunk))
                self.db.execute("INSERT INTO terms(rowid,tokens) VALUES(?,?)", (cur.lastrowid, tokens))
            if dim:
                self.db.execute("UPDATE config SET v=? WHERE k='dim'", (str(dim),))
            self._changed()
        return True

    def index_files(self, root):
        """Upsert UTF-8 .md/.txt files, identified by relative POSIX path. Does not prune."""
        root = Path(root)
        if not root.is_dir():
            raise ValueError("root is not a directory")
        changed = unchanged = 0
        for path in sorted(root.rglob("*")):
            if (path.suffix.lower() not in {".md", ".txt"} or path.is_symlink()
                    or not path.is_file() or not path.resolve().is_relative_to(root.resolve())):
                continue
            updated = self.upsert(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
            changed += int(updated)
            unchanged += int(not updated)
        return {"changed": changed, "unchanged": unchanged}

    def remove(self, source):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._erase_chunks(source)
            removed = self.db.execute("DELETE FROM docs WHERE source=?", (source,)).rowcount
            if removed:
                self._changed()
        return bool(removed)

    def _dense(self, query_vector, limit, min_similarity):
        import numpy as np

        rev = self._setting("revision")
        if self._vector_cache is None or self._vector_cache[0] != rev:
            rows = self.db.execute("SELECT id, vec FROM chunks ORDER BY id").fetchall()
            if not rows:
                return []
            ids = [r[0] for r in rows]
            matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(len(ids), -1)
            self._vector_cache = (rev, ids, matrix)
        _, ids, matrix = self._vector_cache
        scores = np.einsum("ij,j->i", matrix, query_vector)
        # Stable ID tie-break even at the shortlist boundary.
        order = np.argsort(-scores, kind="stable")[:limit]
        return [ids[i] for i in order if scores[i] >= min_similarity]

    def search(self, question, *, mode="auto", limit=4, min_similarity=0.30):
        """fast = indexed BM25; hybrid = BM25 + cached dense cosine + reciprocal rank fusion."""
        if not isinstance(question, str) or not question.strip() or len(question) > 8000:
            raise ValueError("question must be 1..8000 characters")
        if mode not in {"auto", "fast", "hybrid"} or not 1 <= limit <= 20 or not -1 <= min_similarity <= 1:
            raise ValueError("invalid search options")
        hybrid = mode == "hybrid" or (mode == "auto" and self.embed is not None)
        if hybrid and self.embed is None:
            raise ValueError("hybrid requires an index initialized with an embedding provider")
        term_list = list(dict.fromkeys(_terms(question)))[:128]
        expression = " OR ".join('"' + token + '"' for token in term_list)
        n = max(20, limit * 4)
        query = None
        if hybrid and int(self._setting("dim")):  # network call, so outside the read transaction
            query = _vector_batch(self.embed([question]), 1, int(self._setting("dim")))[0]
        # Every ranking and retrieved source below belongs to one consistent snapshot.
        with self.db:
            self.db.execute("BEGIN")
            ranked = []
            if expression:
                ranked.append([r[0] for r in self.db.execute(
                    "SELECT rowid FROM terms WHERE terms MATCH ? ORDER BY rank LIMIT ?", (expression, n))])
            if query is not None:
                ranked.append(self._dense(query, n, min_similarity))
            fused = {}
            for ranking in ranked:
                for position, chunk_id in enumerate(ranking, 1):
                    fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + position)
            hits = []
            for chunk_id in sorted(fused, key=lambda i: (-fused[i], i))[:limit]:
                source, start, s = self.db.execute(
                    "SELECT source,start,text FROM chunks WHERE id=?", (chunk_id,)).fetchone()
                hits.append(Hit(source, start, start + len(s), s))
            return hits

    def _prepare(self, question, max_context_chars, options):
        if not 32 <= max_context_chars <= 16000:
            raise ValueError("max_context_chars must be 32..16000")
        sources, sections = [], []
        remaining = max_context_chars
        for hit in self.search(question, **options):
            prefix = f"[{len(sources)+1}] "
            available = remaining - len(prefix) - (2 if sections else 0)
            if available < 1:
                break
            excerpt = hit.text[:available]
            sections.append(prefix + excerpt)
            sources.append(Hit(hit.source, hit.start, hit.start + len(excerpt), excerpt))
            remaining = available - len(excerpt)
        return tuple(sources), "\n\n".join(sections)

    def ask(self, question, *, generate=None, max_context_chars=2400, **search_options):
        """generate(question, evidence) -> str. Without a generator, return labeled excerpts."""
        sources, evidence = self._prepare(question, max_context_chars, search_options)
        if not sources:
            return Answer("No matching evidence.", ())
        return Answer(generate(question, evidence) if generate else evidence, sources)

    def stream(self, question, generate_stream, *, max_context_chars=2400, **search_options):
        """Yield ('sources', tuple[Hit,...]) then ('text', str) as deltas arrive."""
        sources, evidence = self._prepare(question, max_context_chars, search_options)
        yield "sources", sources
        if not sources:
            yield "text", "No matching evidence."
            return
        for delta in generate_stream(question, evidence):
            if delta:
                yield "text", delta
