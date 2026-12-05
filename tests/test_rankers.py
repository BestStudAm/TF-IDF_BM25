from collections import Counter
from math import log, log2

import numpy as np
import pytest
from rank_bm25 import BM25L, BM25Okapi, BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer

from bm25_research.algorithms import METHODS, Ranker, bm25adpt_fit, bm25t_k1, exact_top_k
from bm25_research.indexing import Index, build_index


DOCS = [
    ("z", ["term"], ["term", "other"]),
    ("b", [], ["other", "x", "y"]),
    ("a", ["x"], ["x", "x", "x", "per"]),
    ("v", [], []),
    ("d", ["q"], ["y"]),
]


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "index"
    build_index(path, lambda: ((d, Counter(a), Counter(b)) for d, a, b in DOCS))
    with Index(path) as idx:
        yield idx


def scores(index, name, query, params=None):
    model = Ranker(index, name, params)
    return dict(model.search(model.prepare_query(query), index.n))


@pytest.mark.parametrize("method,library,offset", [
    ("bm25", BM25Okapi, lambda i: 0),
    ("bm25plus", BM25Plus, lambda i: i),
])
def test_bm25_library_exact_matches_and_nonmatches(index, method, library, offset):
    options = dict(k1=1., b=.5)
    expected = library([a + b for _, a, b in DOCS], **options)
    # Nonnegative IDF; subtract the library's Plus bonus for absent terms.
    query = ["term", "term", "other"]
    actual = scores(index, method, query, options)
    for (d, a, b), ref in zip(DOCS, expected.get_scores(query), strict=True):
        baseline = sum(offset(expected.idf[t]) for t in query if t not in a + b)
        assert actual[d] == pytest.approx(ref - baseline, abs=1e-12)


def test_bm25l_table_formula_and_library_difference(index):
    settings = dict(k1=1., b=0., delta=.5)
    corpus = [a + b for _, a, b in DOCS]
    library = BM25L(corpus, **settings)
    scores_l = scores(index, "bm25l", ["term"], settings)
    # Kamphuis et al., Table 1: rank-bm25 0.2.2 adds a raw-TF multiplier.
    reference = log(6 / 1.5) * 5 / 3.5
    assert scores_l["z"] == pytest.approx(reference)
    assert library.get_scores(["term"])[0] == pytest.approx(2 * reference)
    assert set(scores_l.values()) == {scores_l["z"], 0.}


@pytest.mark.parametrize("sublinear", [False, True])
def test_cosine_sklearn(index, sublinear):
    vec = TfidfVectorizer(analyzer=str.split, sublinear_tf=sublinear)
    docs = vec.fit_transform([" ".join(a + b) for _, a, b in DOCS])
    query = ["term", "term", "other", "unknown"]
    expected = (docs @ vec.transform([" ".join(query)]).T).toarray().ravel()
    actual = scores(index, "tfidf", query, {"sublinear": sublinear})
    assert [actual[d] for d, *_ in DOCS] == pytest.approx(expected)


def test_bm25f_combines_fields_before_saturation(index):
    actual = scores(index, "bm25f", ["term"], {"k1": 2., "b_title": 1., "b_text": .5})
    # There are three title tokens and ten body tokens in five documents.
    # z: c = 2*1/(1/.6) + 1/(.5+.5*2/2) = 2.2.
    assert actual["z"] == pytest.approx(log(4.5 / 1.5) * 2.2 / 4.2)
    assert actual["v"] == 0


def test_adpt_analytic_minimum():
    # df0=100, df1=10, df2=3, df3=1, df4=0. G peaks at r=2.
    k, gain = bm25adpt_fit([1] * 7 + [2, 2, 3], 100)
    assert gain == pytest.approx(log2((3.5 / 11) / (10.5 / 101)))
    g2 = log2((1.5 / 4) / (10.5 / 101))
    # At the minimum S(2)=G2/G1; this solution is interior to [.001, 10].
    assert (2 * (1 + k) / (2 + k)) == pytest.approx(g2 / gain, abs=1e-12)
    assert bm25adpt_fit([.2], 100)[0] == .001
    assert bm25adpt_fit([1, 1], 2)[1] < 0


def test_bm25t_logistic_inverse():
    result = bm25t_k1([log(2), 1., log(4), 0., 1e5])
    assert result[:3] == pytest.approx([.5, 1., 2.])
    assert result[3:] == pytest.approx([1e-8, 1e6])
    with pytest.raises(ValueError):
        bm25t_k1([np.nan])


def test_bm25t_full_score(index):
    # term only occurs in z, twice. At b=0, g(k)=log(3); 1<k<2.
    model = Ranker(index, "bm25t", {"b": 0.})
    k = model.k[index.vocab["term"]]
    assert 1. < k < 2.
    assert k * log(k) / (k - 1) == pytest.approx(log(3))
    query = model.prepare_query(["term"])
    assert model.search(query)[0] == ("z", pytest.approx(log(6 / 1.5) * (k + 1) * 2 / (k + 2)))


def test_top_k_signed_and_boundary_ties(tmp_path):
    path = tmp_path / "neg"
    rows = [("z", {}, {"all": 1}), ("b", {}, {"all": 1}), ("a", {}, {})]
    build_index(path, lambda: iter(rows))
    with Index(path) as idx:
        assert list(scores(idx, "bm25", ["all"])) == ["a", "b", "z"]
    rng = np.random.default_rng(42)
    for n in (1, 3, 100):
        vals = rng.integers(-2, 3, n)
        tie = rng.permutation(n)
        for k in (0, 1, n // 2, n, n + 4):
            assert list(exact_top_k(vals, tie, k)) == sorted(range(n), key=lambda i: (-vals[i], tie[i]))[:k]


@pytest.mark.parametrize("method", METHODS)
def test_model_load_edge_cases_and_repeatability(index, tmp_path, method):
    model = Ranker(index, method)
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = Ranker.load(index, method, {}, path)
    assert not model.search(model.prepare_query([]))
    assert not model.search(model.prepare_query(["unknown"]))
    query = model.prepare_query(["term", "term", "other"])
    assert model.search(query) == loaded.search(query)
    assert all(np.isfinite(s) for _, s in loaded.search(query))


@pytest.mark.parametrize("method", METHODS)
def test_long_and_empty(index, tmp_path, method):
    path = tmp_path / "long"
    repeated = [("z", {}, {"m": 10**7}), ("a", {}, {}), ("b", {"m": 1}, {})]
    build_index(path, lambda: iter(repeated))
    with Index(path) as idx:
        answer = scores(idx, method, ["m", "m"])
        assert len(answer) == 3 and all(np.isfinite(list(answer.values())))


def test_empty_vocabulary(tmp_path):
    path = tmp_path / "empty"
    build_index(path, lambda: iter([("a", {}, {})]))
    with Index(path) as idx:
        for method in METHODS:
            assert not Ranker(idx, method).search(())
