import sqlite3
import tempfile
import unittest
from pathlib import Path

from knowledge_base import KnowledgeBase


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "test.sqlite3"

    def test_initialize_update_reopen_search_ask_remove(self):
        files = self.root / "docs"
        files.mkdir()
        (files / "地域.md").write_text("日本客服在大阪。", encoding="utf8")
        (files / "sla.txt").write_text("Priority response within 48 hours.", encoding="utf8")
        with KnowledgeBase(self.path) as kb:
            self.assertEqual(kb.index_files(files), {"changed": 2, "unchanged": 0})
            self.assertEqual(kb.index_files(files), {"changed": 0, "unchanged": 2})
        with KnowledgeBase(self.path) as kb:
            self.assertEqual(kb.search("客服在哪里")[0].source, "地域.md")
            (files / "sla.txt").write_text("Gold support replies in 2 hours.", encoding="utf8")
            self.assertEqual(kb.index_files(files), {"changed": 1, "unchanged": 1})
            self.assertFalse(kb.search("48"))
            calls = []

            def generate(q, context):
                calls.append((q, context))
                return "2 hours [1]"

            result = kb.ask("gold support?", generate=generate)
            self.assertEqual(result.text, "2 hours [1]")
            self.assertEqual(result.sources[0].text, "Gold support replies in 2 hours.")
            self.assertEqual(len(calls), 1)
            self.assertEqual(kb.ask("nonexistentxyz", generate=generate).sources, ())
            self.assertEqual(len(calls), 1)
            self.assertTrue(kb.remove("sla.txt"))
            self.assertFalse(kb.search("Gold"))
            self.assertFalse(kb.remove("missing"))

    def test_budget_offsets_and_actual_stream_deltas(self):
        with KnowledgeBase(self.path) as kb:
            kb.upsert("big", "head " + "relevant " * 1600)
            calls = []

            def stream(q, context):
                calls.append(context)
                yield "one "
                yield "two [1]"

            events = kb.stream("relevant", stream, max_context_chars=1150)
            kind, hits = next(events)
            self.assertEqual(kind, "sources")
            self.assertFalse(calls)
            self.assertEqual(next(events), ("text", "one "))
            self.assertEqual(list(events), [("text", "two [1]")])
            self.assertEqual(len(calls[0]), 1150)
            original = "head " + "relevant " * 1600
            for h in hits:
                self.assertEqual(original[h.start:h.end], h.text)

    def test_hybrid_semantic_and_fast_bypass(self):
        calls = []

        def embed(texts):
            calls.append(texts)
            return [[1, 0] if any(w in s for w in ["salary", "remuneration"]) else [0, 1] for s in texts]

        with KnowledgeBase(self.path, embed=embed, embedding_id="fixture:v1") as kb:
            kb.upsert("guide", "salary schedules")
            kb.upsert("route", "commuting details")
            calls.clear()
            self.assertFalse(kb.upsert("guide", "salary schedules"))
            self.assertFalse(kb.search("remuneration", mode="fast"))
            self.assertEqual(calls, [])
            self.assertEqual(kb.search("remuneration")[0].source, "guide")
            self.assertEqual(calls, [["remuneration"]])
            with KnowledgeBase(self.path, embed=embed, embedding_id="fixture:v1") as other:
                other.upsert("guide", "transport notes")
            self.assertFalse(kb.search("remuneration"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            KnowledgeBase(self.path, embed=embed, embedding_id="other:v1")
        with KnowledgeBase(self.path, embed=embed, embedding_id="fixture:v1") as kb:
            self.assertFalse(kb.search("salary", mode="fast"))

    def test_failed_update_keeps_previous_document(self):
        def embed(texts):
            return [[float("nan"), 2] if "bad" in x else [1, 0] for x in texts]
        with KnowledgeBase(self.path, embed=embed, embedding_id="x") as kb:
            kb.upsert("ref", "previous edition")
            with self.assertRaises(ValueError):
                kb.upsert("ref", "bad edition")
            self.assertEqual(kb.search("previous", mode="fast")[0].text, "previous edition")
            self.assertFalse(kb.search("bad", mode="fast"))
            kb.upsert("ref", "")
            self.assertFalse(kb.search("previous", mode="fast"))

    def test_empty_and_invalid_options(self):
        with KnowledgeBase(self.path) as kb:
            self.assertFalse(kb.search('"! OR / *'))
            for opts in ({"mode": "hybrid"}, {"limit": 0}, {"mode": "bogus"}):
                with self.assertRaises(ValueError):
                    kb.search("hello", **opts)
            with self.assertRaises(ValueError):
                kb.ask("hello", max_context_chars=1)
            with self.assertRaisesRegex(ValueError, "directory"):
                kb.index_files(self.root / "absent")

    def test_slow_embedding_does_not_block_other_connections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.sqlite3"

            def embed(texts):
                # A second connection must be able to write while the provider is still working.
                other = sqlite3.connect(path, timeout=0)
                other.execute("UPDATE config SET v=v WHERE k='revision'")
                other.commit()
                other.close()
                return [[1.0, 0.0] for _ in texts]

            with KnowledgeBase(path, embed=embed, embedding_id="fixture") as kb:
                self.assertTrue(kb.upsert("a", "alpha"))
                self.assertEqual(kb.search("alpha")[0].source, "a")


if __name__ == "__main__":
    unittest.main()
