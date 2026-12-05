from collections import Counter
from math import log, log2

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from bm25_research.algorithms import Ranker, bm25adpt_fit
from bm25_research.indexing import Index, build_index
from bm25_research.verification.__main__ import verify_ranks


def test_adpt_multiple_thresholds_against_scalar_solver():
    n = 900
    freqs = [1.] * 60 + [2.] * 20 + [3.] * 8 + [4.] * 4 + [5.] * 8
    p0 = 100.5 / 901
    gains = [log2(p / p0) for p in (40.5 / 101, 20.5 / 41, 12.5 / 21, 8.5 / 13)]
    assert gains == sorted(gains)
    def loss(k):
        return sum((g / gains[0] - r * (1 + k) / (r + k)) ** 2 for r, g in enumerate(gains, 1))
    expected = minimize_scalar(loss, bounds=(.001, 10), method="bounded", options={"xatol": 1e-12})
    k, gain = bm25adpt_fit(freqs, n)
    assert gain == pytest.approx(gains[0])
    # Compare objective values rather than the fitted k.
    assert 0. < k < 10.
    assert loss(k) == pytest.approx(expected.fun, rel=0, abs=1e-11)


def test_term_statistics_reestimated_and_bm25t_dense_reference(tmp_path):
    corpus = [
        ("a", "слово", "слово лес дорога"),
        ("b", "лес", "слово слово слово ночь"),
        ("c", "", "дорога ночь"),
        ("d", "слово", "слово " * 20),
    ]
    moments, fitted = [], []
    for size in (3, 4):
        data = [(d, Counter(t.split()), Counter(x.split())) for d, t, x in corpus[:size]]
        dst = tmp_path / str(size)
        build_index(dst, lambda: iter(data))
        with Index(dst) as idx:
            model = Ranker(idx, "bm25t", {"b": .6})
            query = model.prepare_query(["слово", "слово", "лес"])
            actual = dict(model.search(query))
            lengths = [sum(a.values()) + sum(b.values()) for _, a, b in data]
            avg = sum(lengths) / size
            expected = dict.fromkeys((d for d, *_ in data), 0.)
            for term, weight in (("слово", 2), ("лес", 1)):
                normalized = {d: (a[term] + b[term]) / (.4 + .6 * length / avg)
                              for (d, a, b), length in zip(data, lengths) if a[term] + b[term]}
                moment = sum(log(1 + c) for c in normalized.values()) / len(normalized)
                def residual(k):
                    return (1. if k == 1 else k * log(k) / (k - 1)) - moment
                k = brentq(residual, 1e-8, 1e6)
                if term == "слово":
                    moments.append(moment)
                    fitted.append(model.k[idx.vocab[term]])
                for d, c in normalized.items():
                    expected[d] += weight * log((size + 1) / (len(normalized) + .5)) * (k + 1) * c / (k + c)
            assert actual == pytest.approx(expected, rel=1e-10)
    assert not np.isclose(*moments)
    assert not np.isclose(*fitted)


def test_verifier_rejects_duplicate_and_nonfinite_ranks(tmp_path):
    rows = ["q,d,1,1", "q,d,2,1"]
    (tmp_path / "ranking.trec").write_text("q Q0 d 1 100 bm25\nq Q0 d 2 99 bm25\n")
    path = tmp_path / "scores.csv"
    path.write_text("query_id,doc_id,rank,score\n" + "\n".join(rows))
    with pytest.raises(ValueError, match="Invalid ranking record"):
        verify_ranks(tmp_path, "bm25", {"d"}, {"q": {"d": 1}})
    path.write_text("query_id,doc_id,rank,score\nq,d,1,nan\n")
    with pytest.raises(ValueError, match="Invalid ranking order"):
        verify_ranks(tmp_path, "bm25", {"d"}, {"q": {"d": 1}})


def test_bootstrap_clusters_repeated_queries():
    from bm25_research.verification.analysis import paired_query_ci

    # Differences cancel only when seed observations stay grouped by query.
    points = [[-1., 0., 1.], [1., 0., -1.]]
    assert paired_query_ci(points, 1000) == (0., 0.)
    with pytest.raises(ValueError, match="finite"):
        paired_query_ci([[float("inf")]])


def test_full_statistics_and_report_sections(tmp_path):
    from pathlib import Path
    import shutil

    from bm25_research.algorithms import METHODS
    from bm25_research.util import write_json
    from bm25_research.verification.analysis import ALL, final_tables
    from bm25_research.verification.report import generate

    run = tmp_path / "run"
    sizes, seeds = [20000, 500000], [42, 123, 2026]
    state = {"environment": {"os": "fixture", "physical_cores": 1, "logical_cores": 1,
                             "total_ram_bytes": 1, "python": "3.12", "versions": {"numpy": "fixture"}},
             "subset": {"pinned_documents": 2, "pinned_positives": 1}}
    chosen = {"tuning_size": 50000, "n_queries": 300, "preprocessing": "stem",
              "params": {m: {} for m in METHODS}}
    write_json(run / "status.json", state)
    write_json(run / "chosen.json", chosen)
    rows = []
    for size in sizes:
        for i, method in enumerate(METHODS):
            for seed in seeds:
                directory = run / f"{seed}-{size}-{method}"
                directory.mkdir()
                (directory / "per_query.csv").write_text(f"query_id,ndcg@10\nq,{.5 + i / 100}\n", encoding="utf-8")
                rows.append(dict.fromkeys(ALL, 1.) | {"algorithm": method, "seed": seed, "size": size,
                                                      "ndcg@10": .5 + i / 100})
    avg, comparisons, scaling, title = final_tables(run, sizes, seeds, rows)
    assert len(avg) == 14 and len(comparisons) == 28 and len(scaling) == 7 and not title
    assert comparisons[-1]["ndcg@10_absolute_mean"] == pytest.approx(.05)
    assert comparisons[-1]["ndcg_ci_high"] == pytest.approx(.05)
    assert (run / "comparison_ru.csv").is_file()
    (tmp_path / "docs").mkdir()
    src = Path(__file__).resolve().parents[1] / "docs/report_template.md"
    shutil.copyfile(src, tmp_path / "docs/report_template.md")
    output = generate(tmp_path, run, {"configs": 42, "queries": 1, "sizes": sizes, "seeds": seeds},
                      avg, comparisons, scaling, title, run / "final_plots")
    text = output.read_text(encoding="utf-8")
    assert [int(line.split()[1].rstrip(".")) for line in text.splitlines() if line.startswith("## ")] == list(range(1, 21))
    assert text.count("![") == 12
