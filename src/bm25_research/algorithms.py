"""Scorers over common postings. Equations and policies: docs/algorithms.md."""

from collections import Counter
from math import isfinite, log2

import numpy as np


METHODS = ("tfidf", "bm25", "bm25plus", "bm25l", "bm25adpt", "bm25t", "bm25f")
DEFAULTS = {
    "tfidf": {"sublinear": False},
    "bm25": {"k1": 1.2, "b": .75},
    "bm25plus": {"k1": 1.2, "b": .75, "delta": 1.0},
    "bm25l": {"k1": 1.2, "b": .75, "delta": .5},
    "bm25adpt": {"b": .75},
    "bm25t": {"b": .75},
    "bm25f": {"k1": 1.2, "b_title": .3, "b_text": .75, "w_title": 2., "w_text": 1.},
}


def _moment(log_k):
    """k log(k)/(k-1), expressed in terms of log(k)."""
    denominator = -np.expm1(-log_k)
    return np.divide(log_k, denominator, out=np.ones_like(log_k), where=log_k != 0)


def bm25t_k1(moment):
    """Monotonic inversion of the log-logistic moment, in log-space."""
    moment = np.asarray(moment, dtype=np.float64)
    if not np.all(np.isfinite(moment) & (moment >= 0)):
        raise ValueError("Invalid BM25T moment")
    lo = np.full_like(moment, np.log(1e-8))
    hi = np.full_like(moment, np.log(1e6))
    for _ in range(44):
        mid = (lo + hi) / 2
        below = _moment(mid) < moment
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return np.exp((lo + hi) / 2)


def bm25adpt_fit(c, n):
    """Return (k1, G1) from cumulative, rounded normalized frequencies."""
    c = np.asarray(c, dtype=np.float64)
    if not c.size or not np.isfinite(c).all() or np.any(c <= 0) or n < c.size:
        raise ValueError("Invalid BM25-Adpt collection statistics")
    df1 = c.size
    df2 = np.count_nonzero(c >= 1.5)
    base = -log2((df1 + .5) / (n + 1))
    g1 = base + log2((df2 + .5) / (df1 + 1))
    floor = .001
    if df2 == 0 or g1 <= 1e-12:
        return floor, g1
    sorted_c = np.sort(c)
    normalized_gains = []
    prev, current, r = g1, df2, 2
    while current:
        following = int(df1 - sorted_c.searchsorted(r + .5))
        value = base + log2((following + .5) / (current + 1))
        if value < prev:
            break
        normalized_gains.append(value / g1)
        current, prev, r = following, value, r + 1
    if not normalized_gains:
        return floor, g1
    if len(normalized_gains) == 1:  # solve 2(k+1)/(k+2) = target
        target = normalized_gains[0]
        k = 10. if target >= 2 else max(floor, min(10., 2 * (target - 1) / (2 - target)))
        return k, g1
    ranks = np.arange(2, r, dtype=np.float64)
    target = np.asarray(normalized_gains)

    def objective(k):
        residual = target - (k + 1) * ranks / (k + ranks)
        return float(np.sum(residual * residual))

    # Deterministic coarse scan followed by local refinement of every grid basin.
    grid = np.linspace(floor, 10., 33)
    values = [objective(k) for k in grid]
    best = min(zip(values, grid, strict=True))
    for i in range(1, len(grid) - 1):
        if values[i] > min(values[i - 1], values[i + 1]):
            continue
        a, b = grid[i - 1], grid[i + 1]
        for _ in range(28):
            l, h = (2 * a + b) / 3, (a + 2 * b) / 3
            if objective(l) <= objective(h):
                b = h
            else:
                a = l
        k = (a + b) / 2
        best = min(best, (objective(k), k))
    return float(best[1]), g1


def length_norm(lengths, mean, b):
    norm = 1 - b + b * (lengths / mean) if mean else np.ones_like(lengths, dtype=np.float64)
    return np.where(norm > 0, norm, 1.)


def _saturation(c, k):
    return (k + 1) * c / (k + c)


class Ranker:
    def __init__(self, index, method, params=None, check=lambda: None, state=None):
        self.index, self.method = index, method
        defaults = DEFAULTS[method]
        params = params or {}
        if params.keys() - defaults.keys():
            raise ValueError(f"Unknown parameters for {method}: {params.keys() - defaults.keys()}")
        self.params = p = defaults | params
        for key, value in p.items():
            if key == "sublinear":
                valid = isinstance(value, bool)
            else:
                valid = isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
                if valid:
                    valid = (0 <= value <= 1 if key.startswith("b") else value > 0 if key == "k1" else value >= 0)
            if not valid:
                raise ValueError(f"Invalid parameter {key}={value!r}")
        if method == "bm25f" and not (p["w_title"] or p["w_text"]):
            raise ValueError("At least one field weight must be positive")
        n = index.n
        lengths = index.maps["lengths"]
        means = index.metadata["mean_fields"]
        self.norm = length_norm(lengths.sum(axis=1), sum(means), p.get("b", 0.))
        self.field_norm = None
        if method == "bm25f":
            self.field_norm = [length_norm(lengths[:, i], means[i], p[f"b_{field}"])
                               for i, field in enumerate(("title", "text"))]
        df = np.diff(index.pointers)
        self.k = self.doc_norm = None
        if state is not None:
            self.idf = state["idf"]
            self.k = state.get("k")
            self.doc_norm = state.get("doc_norm")
        elif method == "tfidf":
            self.idf = np.log((n + 1) / (df + 1)) + 1
            self.doc_norm = np.zeros(n)
            self._calculate_posting_stats(df, check)
            np.sqrt(self.doc_norm, out=self.doc_norm)
        elif method in ("bm25", "bm25f"):
            self.idf = np.log((n - df + .5) / (df + .5))
        elif method == "bm25plus":
            self.idf = np.log((n + 1) / df)
        elif method in ("bm25l", "bm25t"):
            self.idf = np.log((n + 1) / (df + .5))
            if method == "bm25t":
                self._calculate_posting_stats(df, check)
        else:
            self.idf, self.k = np.empty(index.v), np.empty(index.v)
            for t in range(index.v):
                if t % 2048 == 0:
                    check()
                docs, a, b = index.posting(t)
                self.k[t], self.idf[t] = bm25adpt_fit((a.astype(float) + b) / self.norm[docs], n)

    def _tf(self, counts):
        return 1 + np.log(counts) if self.params["sublinear"] else counts

    def _calculate_posting_stats(self, df, check):
        idx = self.index
        is_cosine = self.method == "tfidf"
        if not is_cosine:
            self.k = np.empty(idx.v)
        first = 0
        while first < idx.v:
            bound = int(idx.pointers.searchsorted(idx.pointers[first] + 1_000_000, side="right") - 1)
            last = min(idx.v, first + 8192, max(first + 1, bound))
            self._term_batch(first, last, df, is_cosine, check)
            first = last

    def _term_batch(self, first, last, df, is_cosine, check):
        idx = self.index
        check()
        start, stop = idx.pointers[[first, last]]
        sl = slice(start, stop)
        docs = idx.maps["docs"][sl]
        tf = idx.maps["title"][sl].astype(float) + idx.maps["text"][sl]
        if is_cosine:
            weight = self._tf(tf) * np.repeat(self.idf[first:last], df[first:last])
            np.add.at(self.doc_norm, docs, weight * weight)
        else:
            logs = np.log1p(tf / self.norm[docs])
            moments = np.add.reduceat(logs, idx.pointers[first:last] - start) / df[first:last]
            self.k[first:last] = bm25t_k1(moments)

    def state(self):
        return {key: value for key, value in (("idf", self.idf), ("k", self.k),
               ("doc_norm", self.doc_norm)) if value is not None}

    def save(self, path):
        """Save corpus-specific arrays; caller records index identity and global params."""
        np.savez(path, **self.state())

    @classmethod
    def load(cls, index, method, params, path):
        with np.load(path, allow_pickle=False) as state:
            return cls(index, method, params, state=dict(state))

    def prepare_query(self, tokens):
        counts = Counter(self.index.vocab[t] for t in tokens if t in self.index.vocab)
        return tuple(sorted(counts.items()))

    def _score_term(self, t, docs, title, text, q_weight):
        if self.method == "tfidf":
            tf = self._tf(title.astype(float) + text)
            return q_weight * self.idf[t] * tf / self.doc_norm[docs]
        p = self.params
        if self.method == "bm25f":
            a, b = self.field_norm
            c = p["w_title"] * title / a[docs] + p["w_text"] * text / b[docs]
            return q_weight * self.idf[t] * c / (p["k1"] + c)
        c = (title.astype(float) + text) / self.norm[docs]
        k = self.k[t] if self.k is not None else p["k1"]
        if self.method == "bm25l":
            c += p["delta"]
        tf_weight = _saturation(c, k)
        if self.method == "bm25plus":
            tf_weight += p["delta"]
        return q_weight * self.idf[t] * tf_weight

    def search(self, prepared, top_k=100):
        if top_k <= 0 or not prepared:
            return []
        if self.method == "tfidf":
            t, count = zip(*prepared)
            weights = self._tf(np.asarray(count, dtype=float)) * self.idf[list(t)]
            prepared = zip(t, weights / np.linalg.norm(weights))
        scores = np.zeros(self.index.n)
        for t, q_weight in prepared:
            docs, a, b = self.index.posting(t)
            scores[docs] += self._score_term(t, docs, a, b, q_weight)
        return [(self.index.ids[i], float(scores[i])) for i in exact_top_k(scores, self.index.tie, top_k)]


def exact_top_k(scores, tie, k):
    k = max(0, min(len(scores), k))
    if not k:
        return np.empty(0, dtype=np.intp)
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    higher = np.flatnonzero(scores > cutoff)
    equal = np.flatnonzero(scores == cutoff)
    left = k - higher.size
    if equal.size > left:
        equal = equal[np.argpartition(tie[equal], left - 1)[:left]]
    ids = np.concatenate((higher, equal))
    return ids[np.lexsort((tie[ids], -scores[ids]))]
