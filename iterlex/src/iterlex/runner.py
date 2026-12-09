"""Run a retrieval configuration over a dataset (optionally in parallel threads
— useful for LLM judges whose calls are I/O bound) and write per-query JSONL."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

from .metrics import per_query, summarize


def run_dataset(fn, queries, workers: int = 1, out_path: str | None = None, ks=(2, 5, 10, 20)):
    """``fn(query) -> Trace``. Returns (rows, summary)."""
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            traces = list(ex.map(fn, queries))
    else:
        traces = [fn(q) for q in queries]
    rows = [per_query(q, t, ks) for q, t in zip(queries, traces)]
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            for r, t in zip(rows, traces):
                f.write(json.dumps({**r, "trace": t.to_dict()}) + "\n")
    return rows, summarize(rows)
