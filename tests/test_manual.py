from math import log, log2

import pytest

from bm25_research.algorithms import Ranker, bm25adpt_fit
from bm25_research.indexing import Index, build_index
from bm25_research.evaluation import per_query


def test_manual_shared_collection(tmp_path):
    rows = [
        ("D1", {"маяк": 1}, {"море": 2}),
        ("D2", {"берег": 1}, {"море": 1, "ветер": 1}),
        ("D3", {"лодка": 1}, {"лодка": 2}),
        ("D4", {"город": 1}, {"улица": 2}),
    ]
    path = tmp_path / "manual"
    build_index(path, lambda: iter(rows))
    expected = {
        "tfidf": (.94342524, .30147576),
        "bm25": (log(7 / 3), 0.),
        "bm25plus": (2 * log(5) + 2.375 * log(2.5), 2 * log(2.5)),
        "bm25l": (log(5 / 1.5) * 3.3 / 2.7 + log(2) * 5.5 / 3.7, log(2) * 3.3 / 2.7),
        "bm25adpt": (log2(5 / 6), 0.),
        "bm25t": (log(5 / 1.5) + log(2) * (1 + .8057261943) * 2 / (2 + .8057261943), log(2)),
        "bm25f": (log(7 / 3) * 2 / 3.2, 0.),
    }
    with Index(path) as idx:
        for method, (d1, d2) in expected.items():
            ranker = Ranker(idx, method)
            scores = dict(ranker.search(ranker.prepare_query(["маяк", "море"])))
            assert (scores["D1"], scores["D2"]) == pytest.approx((d1, d2), abs=1e-8), method


def test_manual_informative_gain_and_metrics():
    k, g1 = bm25adpt_fit([1] * 7 + [2, 2, 3], 100)
    assert (k, g1) == pytest.approx((.34433898, log2((3.5 / 11) / (10.5 / 101))))
    m = per_query(["a", "b", "c", "d"] + [str(i) for i in range(5, 11)] + ["e"],
                  {"b": 1, "d": 1, "e": 1})
    assert m == pytest.approx({"p@10": .2, "recall@10": 2/3, "recall@100": 1.,
                              "mrr@10": .5, "map@10": 1/3,
                              "ndcg@10": (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3) + .5)})
