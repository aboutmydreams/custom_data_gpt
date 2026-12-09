"""Evaluation: Recall@k, All-Evidence@k (AE@k: every gold passage in top-k),
evidence precision of the accepted set, judging cost; grouped by hop count;
with percentile-bootstrap confidence intervals."""
from __future__ import annotations

import random
from collections import defaultdict

from .data import Query
from .engine import Trace


def per_query(q: Query, tr: Trace, ks=(2, 5, 10, 20)) -> dict:
    gold = set(q.gold)
    d = {"qid": q.qid, "hops": q.n_hops, "n_judged": tr.n_judged, "rounds": len(tr.rounds)}
    for k in ks:
        top = set(tr.ranking[:k])
        d[f"R@{k}"] = len(gold & top) / len(gold)
        d[f"AE@{k}"] = float(gold <= top)
    acc = {p for p, _, _ in tr.accepted}
    d["acc_n"] = len(acc)
    d["acc_prec"] = len(acc & gold) / len(acc) if acc else None  # undefined when nothing accepted
    d["acc_rec"] = len(acc & gold) / len(gold)
    d["acc_all"] = float(gold <= acc)
    return d


def bootstrap_ci(xs: list[float], n: int = 1000, alpha: float = 0.05, seed: int = 0):
    if not xs:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    bs = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return m, bs[int(alpha / 2 * n)], bs[int((1 - alpha / 2) * n) - 1]


def summarize(rows: list[dict], keys=("R@5", "AE@5", "R@10", "AE@10", "acc_prec", "n_judged"),
              by_hops: bool = True, ci: bool = True) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        if by_hops:
            groups[f"{r['hops']}hop"].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        out[g] = {"n": len(rs)}
        for k in keys:
            xs = [r[k] for r in rs if r.get(k) is not None]
            if ci:
                m, lo, hi = bootstrap_ci(xs)
                out[g][k] = {"mean": m, "lo": lo, "hi": hi}
            else:
                out[g][k] = sum(xs) / len(xs) if xs else float("nan")
    return out


def fmt_table(summary: dict, keys=("R@5", "AE@5", "AE@10", "acc_prec", "n_judged")) -> str:
    lines = ["group  n     " + "  ".join(f"{k:>9}" for k in keys)]
    for g, d in summary.items():
        vals = []
        for k in keys:
            v = d[k]["mean"] if isinstance(d[k], dict) else d[k]
            if v != v:  # nan: e.g. acc_prec when nothing was accepted (BM25, rejecting judge)
                vals.append(f"{'-':>9}")
            else:
                vals.append(f"{v:9.1f}" if k == "n_judged" else f"{100*v:9.2f}")
        lines.append(f"{g:6} {d['n']:<5} " + "  ".join(vals))
    return "\n".join(lines)
