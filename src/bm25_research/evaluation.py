"""trec_eval-compatible binary metrics and linear-gain nDCG."""

from math import log2

import numpy as np


METRICS = ("ndcg@10", "p@10", "recall@10", "recall@100", "mrr@10", "map@10")
DISCOUNTS = [1 / log2(r + 1) for r in range(1, 11)]


def per_query(ranked, qrels):
    grades = [max(0, qrels.get(doc, 0)) for doc in ranked[:100]]
    ideal = sorted((v for v in qrels.values() if v > 0), reverse=True)
    n_rel = len(ideal)
    dcg = sum(a * b for a, b in zip(grades[:10], DISCOUNTS))
    idcg = sum(a * b for a, b in zip(ideal[:10], DISCOUNTS))
    hits = [i for i, g in enumerate(grades[:10], 1) if g > 0]
    return dict(zip(METRICS, (
        dcg / idcg if idcg else 0.,
        len(hits) / 10,
        len(hits) / n_rel if n_rel else 0.,
        sum(g > 0 for g in grades) / n_rel if n_rel else 0.,
        1 / hits[0] if hits else 0.,
        sum(i / r for i, r in enumerate(hits, 1)) / n_rel if n_rel else 0.,
    ), strict=True))


def aggregate(rows):
    if not rows:
        raise ValueError("No queries evaluated")
    return {m: sum(row[m] for row in rows) / len(rows) for m in METRICS}


def paired_interval(a, b, seed=2026, samples=2000):
    if a.keys() != b.keys() or not a:
        raise ValueError("Paired bootstrap requires identical nonempty query sets")
    diff = np.asarray([a[key] - b[key] for key in sorted(a)])
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(samples)]
    return tuple(map(float, np.quantile(means, [.025, .975])))
