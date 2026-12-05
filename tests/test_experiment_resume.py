import csv

import pytest

from bm25_research import experiments
from bm25_research.algorithms import METHODS
from bm25_research.evaluation import METRICS
from bm25_research.util import GIB, MemoryBudget, read_json, write_json


def test_restart_commits_each_success_and_skips_it(monkeypatch, tmp_path):
    seen = []
    folder = tmp_path / "fake_subset"
    subset = {"key": "fixture", "profile": "smoke", "seeds": [42], "sizes": [1000]}
    fake_q = {"q": "запрос"}
    fake_r = {"q": {"d": 1}}
    monkeypatch.setattr(experiments.datasets, "download", lambda path: None)
    monkeypatch.setattr(experiments.preparation, "prepare", lambda *args: (folder, subset))
    monkeypatch.setattr(experiments, "tune", lambda *args: {
        "key": "fixtures", "preprocessing": "basic", "params": {m: {} for m in METHODS}})
    monkeypatch.setattr(experiments, "samples", lambda *args: (fake_q, fake_r))
    monkeypatch.setattr(experiments, "shared_index", lambda *args: (None, {}))
    monkeypatch.setattr(MemoryBudget, "check", lambda *args: None)
    interrupt = True

    def run(path, key, index_path, build, method, *args):
        nonlocal interrupt
        if len(seen) == 1 and interrupt:
            interrupt = False
            raise MemoryError("test memory stop")
        seen.append(method)
        path.mkdir(parents=True, exist_ok=True)
        required = ("per_query.csv", "latencies.csv", "ranking.trec", "scores.csv", "model.npz")
        for name in required:
            (path / name).write_bytes(b"fixture")
        row = dict(status="complete", key=key, algorithm=method, artifact_bytes=dict.fromkeys(required, 7))
        write_json(path / "summary.json", row)
        return row

    monkeypatch.setattr(experiments, "benchmark_one", run)
    budget = MemoryBudget()
    with pytest.raises(MemoryError):
        experiments.benchmark(tmp_path, "smoke", budget)
    path = tmp_path / read_json(tmp_path / "results/smoke/latest.json")["path"]
    failed = read_json(path / "status.json")
    assert failed["status"] == "failed"
    assert failed["completed"] == len(seen) == 1
    assert experiments.benchmark(tmp_path, "smoke", budget) == path
    assert len(seen) == 7 and set(seen) == set(METHODS)
    assert read_json(path / "status.json")["status"] == "complete"
    assert experiments.benchmark(tmp_path, "smoke", budget) == path
    assert len(seen) == 7
    data = read_json(path / "summary.json")
    damaged = next(path.glob(f"*-{data[0]['algorithm']}/scores.csv"))
    damaged.write_bytes(b"truncated")
    experiments.benchmark(tmp_path, "smoke", budget)
    assert len(seen) == 8 and seen[-1] == data[0]["algorithm"]


def test_forecast_safety():
    rows = [dict(size=50_000, algorithm=name, peak_rss_bytes=GIB // 4, build_s=30, preprocessing_s=3,
                 queries=100, elapsed_s=5, end_to_end_mean_ms=1.) for name in METHODS]
    config = dict(sizes=[20_000, 50_000, 500_000], seeds=[42, 123, 2026])
    assert not experiments.forecast(rows, config, 4 * GIB, 8 * GIB, GIB)["allowed"]
    forecast = experiments.forecast(rows, config, 6 * GIB, 8 * GIB, GIB)
    assert forecast["allowed"] and forecast["estimate_seconds_excluding_sampling"] > 1800
    with pytest.raises(ValueError, match="Incomplete"):
        experiments.forecast(rows[:-1], config, 6 * GIB, 8 * GIB, GIB)


def test_rank_file_preserves_ties(tmp_path):
    from bm25_research.experiments import benchmark_one
    from bm25_research.indexing import build_index

    index = tmp_path / "index"
    build_index(index, lambda: iter((("b", {}, {"слово": 1}), ("a", {}, {"слово": 1}), ("c", {}, {}))))
    output = tmp_path / "run"
    build = dict(build_s=0, build_peak_rss_bytes=0, preprocessing_s=0)
    result = benchmark_one(output, "k", index, build, "tfidf", {}, "basic",
                           {"q": "слово"}, {"q": {"a": 1}}, 42, 3, MemoryBudget(reserve=0))
    fields = [line.split() for line in (output / "ranking.trec").read_text().splitlines()]
    assert [row[2] for row in fields] == ["a", "b", "c"]
    assert [row[4] for row in fields] == ["100", "99", "98"]
    assert all(m in result for m in METRICS)
    with (output / "latencies.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6 and {x["repeat"] for x in rows} == {"1", "2", "3"}
