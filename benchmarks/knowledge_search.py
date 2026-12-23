"""Run from repository root: python -m benchmarks.knowledge_search"""
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

from knowledge_base import KnowledgeBase


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.sqlite3"
        t = time.perf_counter()
        with KnowledgeBase(path) as kb:
            for i in range(1000):
                kb.upsert(f"guide-{i:04d}", (f"Ticket SKU{i:05d}: SLA and returns for region {i%11}. "
                                            "本商品的编号与处理说明。\n") * 12)
        build_seconds = time.perf_counter() - t
        with KnowledgeBase(path) as kb:
            samples, correct = [], 0
            for i in range(105):
                sku = i * 53 % 1000
                t = time.perf_counter()
                result = kb.search(f"SKU{sku:05d}", mode="fast")
                ms = (time.perf_counter() - t) * 1000
                if i >= 5:
                    samples.append(ms)
                    correct += int(bool(result) and result[0].source == f"guide-{sku:04d}")
        print(f"Python {sys.version.split()[0]}, SQLite {sqlite3.sqlite_version}; 1000 synthetic documents")
        print(f"build={build_seconds:.3f}s; db={path.stat().st_size} bytes; top1={correct}/100")
        print(f"warm fast search P50={statistics.median(samples):.3f}ms; P95={sorted(samples)[94]:.3f}ms")


if __name__ == "__main__":
    main()
