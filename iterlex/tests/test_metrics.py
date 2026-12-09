import math

from iterlex.data import Query
from iterlex.engine import Trace
from iterlex.metrics import bootstrap_ci, fmt_table, per_query, summarize
from iterlex.runner import run_dataset


def _tr(ranking, accepted=(), n=0):
    t = Trace("q", accepted=list(accepted), ranking=ranking, n_judged=n)
    return t


def test_per_query():
    q = Query("q", "?", "", [1, 2], 2)
    d = per_query(q, _tr([1, 5, 2, 7], [(1, 1.0, 0), (5, 0.9, 1)], n=10), ks=(2, 5))
    assert d["R@2"] == 0.5 and d["AE@2"] == 0.0 and d["R@5"] == 1.0 and d["AE@5"] == 1.0
    assert d["acc_prec"] == 0.5 and d["acc_rec"] == 0.5 and d["acc_all"] == 0.0 and d["n_judged"] == 10
    assert per_query(q, _tr([3]))["acc_prec"] is None


def test_bootstrap_and_summary():
    m, lo, hi = bootstrap_ci([1.0] * 10)
    assert m == lo == hi == 1.0
    assert all(math.isnan(x) for x in bootstrap_ci([]))
    m, lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo < m < hi
    rows = [{"hops": 2, "R@5": 1.0, "n_judged": 4, "acc_prec": None},
            {"hops": 3, "R@5": 0.0, "n_judged": 6, "acc_prec": 1.0}]
    s = summarize(rows, keys=("R@5", "acc_prec", "n_judged"), ci=False)
    assert s["all"]["R@5"] == 0.5 and s["all"]["acc_prec"] == 1.0 and s["2hop"]["n"] == 1
    txt = fmt_table(summarize(rows, keys=("R@5", "n_judged")), keys=("R@5", "n_judged"))
    assert "all" in txt and "50.00" in txt and "5.0" in txt


def test_run_dataset_writes_jsonl(tmp_path):
    qs = [Query("a", "?", "", [1], 1), Query("b", "?", "", [2], 1)]
    out = tmp_path / "sub" / "r.jsonl"
    rows, summ = run_dataset(lambda q: _tr([1, 2]), qs, workers=2, out_path=str(out))
    assert [r["R@2"] for r in rows] == [1.0, 1.0] and summ["all"]["n"] == 2
    assert len(out.read_text().splitlines()) == 2 and '"trace"' in out.read_text()
