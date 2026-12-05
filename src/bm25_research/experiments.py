import csv
import hashlib
import importlib.metadata
import itertools
import os
import platform
import random
import shutil
import sys
import threading
from pathlib import Path
from time import perf_counter_ns, time_ns

import numpy as np
import psutil

from . import datasets, preparation
from .algorithms import DEFAULTS, METHODS, Ranker
from .evaluation import aggregate, per_query
from .indexing import Index, build_index
from .preprocessing import PROFILES, Preprocessor
from .util import GIB, MemoryBudget, fingerprint, read_json, write_csv, write_json


THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
REPEATS = 3


def environment(root):
    packages = ("numpy", "psutil", "matplotlib", "pymorphy3", "pymorphy3-dicts-ru", "snowballstemmer")
    return {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version,
            "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
            "threads": {k: os.environ.get(k) for k in THREAD_ENV},
            "versions": {p: importlib.metadata.version(p) for p in packages},
            "total_ram_bytes": psutil.virtual_memory().total,
            "available_ram_bytes": psutil.virtual_memory().available,
            "free_disk_bytes": shutil.disk_usage(root).free}


def revision():
    return fingerprint({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in Path(__file__).parent.glob("*.py") if p.stem not in ("__main__", "visualization")})


def samples(folder, label):
    data = read_json(folder / "queries.json")[label]
    queries = {r["query_id"]: r["query_text"] for r in data["queries"]}
    qrels = {q: {} for q in queries}
    for r in data["qrels"]:
        qrels[r["query_id"]][r["doc_id"]] = r["relevance"]
    return queries, qrels


def shared_index(root, folder, subset, seed, size, profile, budget):
    identity = fingerprint([1, subset["key"], seed, size, profile, revision()])
    path = root / "indexes" / identity[:20]
    details = path / "build.json"
    if details.exists():
        return path, read_json(details)
    if path.exists():
        # A previous build committed the index but not its timings: keep it, do not
        # mark it complete or overwrite it.
        path.rename(path.with_name(f"{path.name}.untimed-{time_ns()}"))
    if shutil.disk_usage(root).free < GIB:
        raise OSError("Less than 1 GiB of free disk space")
    print(f"Index {subset['profile']} {seed=} {size=} {profile=}", flush=True)
    rows, prep_s, misses = preparation.tokens(root, folder, seed, size, profile, budget)
    start = perf_counter_ns()
    build_index(path, rows, budget.check)
    result = {"build_s": (perf_counter_ns() - start) / 1e9, "preprocessing_s": prep_s,
              "preprocessing_cache_misses": misses, "index_key": identity, "build_peak_rss_bytes": budget.peak}
    write_json(details, result)
    return path, result


def grid(method):
    """Reproducible bounded search; include defaults as first candidate."""
    default = DEFAULTS[method]
    yield default
    if method == "tfidf":
        candidates = [{"sublinear": True}]
    elif method in ("bm25adpt", "bm25t"):
        candidates = [{"b": b} for b in (0., .3, .6, .9, 1.)]
    elif method == "bm25f":
        # Include the title ablation; varying both weights together is redundant with k1.
        candidates = [default | {key: v} for key, values in (
            ("k1", (.6, 2.)), ("w_title", (0., 1., 4.)), ("w_text", (.5, 2.)),
            ("b_title", (0., .8)), ("b_text", (.3, 1.))
        ) for v in values]
    elif method == "bm25":
        candidates = [dict(k1=k, b=b) for k, b in itertools.product((.7, 1.2, 1.8), (.3, .75, .95))]
    else:
        candidates = [default | {"k1": k, "b": b} for k, b in itertools.product((.7, 1.8), (.3, .75, .95))]
        candidates += [default | {"delta": d} for d in (0., .25, 1.5)]
    yield from (p for p in candidates if p != default)


def tune(root, folder, subset, budget):
    identity = fingerprint([subset["key"], revision(), environment(root)["versions"]])
    out = root / "results" / "tuning" / identity[:20]
    out.mkdir(parents=True, exist_ok=True)
    write_json(root / "results" / "tuning" / "latest.json", {"path": str(out.relative_to(root))})
    chosen = out / "chosen.json"
    if chosen.exists():
        return read_json(chosen)
    queries, qrels = samples(folder, "tune")
    size, seed = max(subset["sizes"]), subset["seeds"][0]
    trials = []

    def trial(stage, morphology, idx, prepared, method, params):
        trial_key = fingerprint([stage, morphology, method, params])
        path = out / f"{trial_key[:20]}.json"
        if path.exists():
            return read_json(path)
        start = perf_counter_ns()
        model = Ranker(idx, method, params, budget.check)
        values = []
        for i, (q, query) in enumerate(prepared.items()):
            if i % 16 == 0:
                budget.check()
            docs = [doc for doc, _ in model.search(query, 10)]
            values.append(per_query(docs, qrels[q])["ndcg@10"])
        row = {"stage": stage, "preprocessing": morphology, "algorithm": method, "params": params,
               "ndcg@10": sum(values) / len(values), "seconds": (perf_counter_ns() - start) / 1e9}
        print(f"Tune {stage} {morphology} {method} {params}: {row['ndcg@10']:.5f}", flush=True)
        write_json(path, row)
        return row

    def query_inputs(idx, morphology):
        processor = Preprocessor(morphology)
        # Preparation does not depend on algorithm-specific statistics.
        from collections import Counter

        return {q: tuple(sorted(Counter(idx.vocab[t] for t in processor(text) if t in idx.vocab).items()))
                for q, text in queries.items()}

    profiles = PROFILES if subset["profile"] == "pilot" else ("basic",)
    for morphology in profiles:
        path, _ = shared_index(root, folder, subset, seed, size, morphology, budget)
        with Index(path) as idx:
            trials.append(trial("morphology", morphology, idx, query_inputs(idx, morphology),
                                "bm25", DEFAULTS["bm25"]))
    morphology = max(trials, key=lambda x: x["ndcg@10"])["preprocessing"]
    path, _ = shared_index(root, folder, subset, seed, size, morphology, budget)
    parameters = {}
    with Index(path) as idx:
        inputs = query_inputs(idx, morphology)
        for method in METHODS:
            options = grid(method) if subset["profile"] == "pilot" else [DEFAULTS[method]]
            evaluated = [trial("parameters", morphology, idx, inputs, method, p) for p in options]
            trials.extend(evaluated)
            parameters[method] = max(evaluated, key=lambda x: x["ndcg@10"])["params"]
    value = {"preprocessing": morphology, "params": parameters, "subset": subset["key"],
             "tuning_size": size, "tuning_seed": seed, "n_queries": len(queries), "key": identity,
             "trials": trials}
    write_csv(out / "trials.csv", [{**r, "params": fingerprint(r["params"])[:8], **r["params"]} for r in trials])
    write_json(chosen, value)
    return value


class PeakSampler:
    """Sample process RSS outside the query loop; memory limits use explicit checks."""
    def __init__(self, budget):
        self.budget = budget
        self.peak = 0
        self.stop = threading.Event()
        self.error = None

    def _sample(self):
        while not self.stop.is_set():
            try:
                self.budget.check()
            except MemoryError as error:
                self.error = error
                return
            self.peak = self.budget.peak
            self.stop.wait(.04)

    def __enter__(self):
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def check(self):
        if self.error is not None:
            raise self.error
        self.budget.check()
        self.peak = max(self.peak, self.budget.peak)

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()


def load_completed(path, key):
    summary = path / "summary.json"
    if not summary.exists():
        return None
    row = read_json(summary)
    required = ("per_query.csv", "latencies.csv", "ranking.trec", "scores.csv", "model.npz")
    for name in required:
        file = path / name
        if not file.is_file() or file.stat().st_size != row.get("artifact_bytes", {}).get(name):
            return None
    return row if row.get("key") == key and row.get("status") == "complete" else None


def _latency_summary(rows, mode):
    times = np.asarray([r["ms"] for r in rows if r["mode"] == mode])
    return {f"{mode}_mean_ms": float(times.mean()), f"{mode}_median_ms": float(np.median(times)),
            f"{mode}_p95_ms": float(np.quantile(times, .95)), f"{mode}_p99_ms": float(np.quantile(times, .99)),
            f"{mode}_qps": float(1000 * times.size / times.sum())}


def benchmark_one(path, key, index_path, build, method, params, morphology, queries, qrels, seed, size, budget):
    path.mkdir(parents=True, exist_ok=True)
    local_budget = MemoryBudget(budget.limit, budget.reserve)
    orders = []
    for rep in range(REPEATS):
        order = list(queries)
        random.Random(seed + 65537 * rep).shuffle(order)
        orders.append(order)
    model_path = path / "model.npz"
    elapsed_start = perf_counter_ns()
    timings, rankings = [], {}
    with PeakSampler(local_budget) as monitor:
        start = perf_counter_ns()
        idx = Index(index_path)
        index_load_s = (perf_counter_ns() - start) / 1e9
        with idx:
            start = perf_counter_ns()
            model = Ranker(idx, method, params, monitor.check)
            model.save(model_path)
            model_prepare_s = (perf_counter_ns() - start) / 1e9
            del model
            start = perf_counter_ns()
            model = Ranker.load(idx, method, params, model_path)
            load_s = index_load_s + (perf_counter_ns() - start) / 1e9
            processor = Preprocessor(morphology, cache_size=0)
            precomputed = {q: model.prepare_query(processor(text)) for q, text in queries.items()}
            for q in orders[0][:min(24, len(queries))]:
                model.search(precomputed[q])
                model.search(model.prepare_query(processor(queries[q])))
            for rep, order in enumerate(orders):
                modes = ("search", "end_to_end") if rep % 2 == 0 else ("end_to_end", "search")
                for mode in modes:
                    for j, q in enumerate(order):
                        if j % 16 == 0:
                            monitor.check()
                        start = perf_counter_ns()
                        prepared = precomputed[q] if mode == "search" else model.prepare_query(processor(queries[q]))
                        result = model.search(prepared)
                        elapsed_ms = (perf_counter_ns() - start) / 1e6
                        timings.append({"query_id": q, "repeat": rep + 1, "mode": mode, "ms": elapsed_ms})
                        if rep == 0 and mode == "search":
                            rankings[q] = result
            stats = idx.stats()
            monitor.check()
        rows = []
        with (path / "ranking.trec").open("w", encoding="utf-8", newline="\n") as out, \
             (path / "scores.csv").open("w", encoding="utf-8", newline="") as raw:
            writer = csv.writer(raw)
            writer.writerow(("query_id", "doc_id", "rank", "score"))
            for i, q in enumerate(sorted(queries)):
                if i % 32 == 0:
                    monitor.check()
                ranking = rankings[q]
                rows.append({"query_id": q, **per_query([doc for doc, _ in ranking], qrels[q])})
                for rank, (doc, score) in enumerate(ranking, 1):
                    # A strictly decreasing TREC score preserves internal ties in trec_eval.
                    out.write(f"{q} Q0 {doc} {rank} {101 - rank} {method}\n")
                    writer.writerow((q, doc, rank, score))
        write_csv(path / "latencies.csv", timings)
        write_csv(path / "per_query.csv", rows)
        monitor.check()
    required = ("per_query.csv", "latencies.csv", "ranking.trec", "scores.csv", "model.npz")
    summary = {"status": "complete", "key": key, "algorithm": method, "params": params,
               "preprocessing": morphology, "seed": seed, "size": size, "queries": len(queries),
               **aggregate(rows), **_latency_summary(timings, "search"), **_latency_summary(timings, "end_to_end"),
               **build, "model_prepare_s": model_prepare_s, "load_s": load_s,
               "peak_rss_bytes": max(monitor.peak, build["build_peak_rss_bytes"]),
               "query_phase_peak_rss_bytes": monitor.peak, "shared_index_bytes": stats["bytes"],
               "index_bytes": stats["bytes"] + model_path.stat().st_size,
               "elapsed_s": (perf_counter_ns() - elapsed_start) / 1e9,
               "artifact_bytes": {name: (path / name).stat().st_size for name in required}}
    write_json(path / "summary.json", summary)
    return summary


def forecast(pilot_rows, full_config, available, limit, reserve):
    pilot_size = max(row["size"] for row in pilot_rows)
    largest = [row for row in pilot_rows if row["size"] == pilot_size]
    if {r["algorithm"] for r in largest} != set(METHODS):
        raise ValueError("Incomplete pilot")
    factor = max(full_config["sizes"]) / pilot_size
    # Deliberately conservative linear upper planning envelope with margin, not a guarantee.
    peak = 1.3 * factor * max(r["peak_rss_bytes"] for r in largest)
    build_cost = max(r["build_s"] + r["preprocessing_s"] for r in largest)
    q_factor = max(1., full_config.get("test_queries", 1252) / min(r["queries"] for r in largest))
    tuning_cost = sum(r["elapsed_s"] + 2 * r["queries"] * (q_factor - 1) * REPEATS *
                      r["end_to_end_mean_ms"] / 1000 for r in largest)
    seconds = 1.3 * len(full_config["seeds"]) * (build_cost + tuning_cost) * sum(full_config["sizes"]) / pilot_size
    return {"pilot_max_size": pilot_size, "estimate_peak_bytes": int(peak),
            "estimate_seconds_excluding_sampling": seconds, "available_bytes": available,
            "memory_limit_bytes": limit, "reserve_bytes": reserve,
            "allowed": peak <= min(available - reserve, limit)}


def benchmark(root, profile, budget, rerun=False):
    results = root / "results" / profile
    results.mkdir(parents=True, exist_ok=True)
    env = environment(root)
    code = revision()
    raw = root / "data" / "raw" / "miracl-ru"
    pilot_choices = None
    if profile == "full":
        pilot = root / read_json(root / "results/pilot/latest.json")["path"]
        pilot_status = read_json(pilot / "status.json")
        if pilot_status["status"] != "complete" or pilot_status["revision"] != code:
            raise ValueError("Full requires a completed pilot with the same code revision")
        other = pilot_status["environment"]
        if any(other[k] != env[k] for k in ("os", "cpu", "python", "threads", "versions")):
            raise ValueError("Pilot environment differs from the current environment")
        pilot_choices = read_json(pilot / "chosen.json")
        plan = forecast(read_json(pilot / "summary.json"), preparation.settings(root, profile),
                        env["available_ram_bytes"], budget.limit, budget.reserve)
        write_json(results / "forecast.json", plan)
        if not plan["allowed"]:
            raise MemoryError(f"Pilot estimate exceeds current resource budget; see {results / 'forecast.json'}")
    if not all((raw / datasets.CORPUS[0] / name).is_file() for name in datasets.SHARDS):
        datasets.download(raw)
    folder, subset = preparation.prepare(root, raw, profile, budget)
    chosen = pilot_choices or tune(root, folder, subset, budget)
    stable_env = {k: v for k, v in env.items() if k not in ("available_ram_bytes", "free_disk_bytes")}
    key = fingerprint([code, subset["key"], chosen["key"], stable_env, REPEATS])
    run = results / (f"{key[:20]}-r{time_ns()}" if rerun else key[:20])
    run.mkdir(parents=True, exist_ok=True)
    write_json(results / "latest.json", {"path": str(run.relative_to(root))})
    state = {"status": "running", "profile": profile, "revision": code, "environment": env,
             "subset": subset, "subset_path": str(folder.relative_to(root)), "completed": 0,
             "expected": len(subset["sizes"]) * len(subset["seeds"]) * len(METHODS)}
    status_path = run / "status.json"
    write_json(status_path, state)
    write_json(run / "chosen.json", chosen)
    summaries = []
    queries, qrels = samples(folder, "evaluate")
    morphology = chosen["preprocessing"]
    try:
        for seed in subset["seeds"]:
            for size in subset["sizes"]:
                methods = list(METHODS)
                random.Random(seed + size).shuffle(methods)
                for method in methods:
                    conf_key = fingerprint([key, seed, size, method, chosen["params"][method]])
                    directory = run / f"{seed}-{size}-{method}"
                    row = load_completed(directory, conf_key)
                    if row is None:
                        state["active"] = {"seed": seed, "size": size, "algorithm": method,
                                           "params": chosen["params"][method]}
                        write_json(status_path, state)
                        budget.check()
                        build_budget = MemoryBudget(budget.limit, budget.reserve)
                        index_path, build = shared_index(root, folder, subset, seed, size, morphology, build_budget)
                        print(f"Benchmark {profile} {seed=} {size=} {method}", flush=True)
                        row = benchmark_one(directory, conf_key, index_path, build, method,
                                            chosen["params"][method], morphology, queries, qrels, seed, size, budget)
                    summaries.append(row)
                    state["completed"] = len(summaries)
                    write_json(run / "summary.json", summaries)
                    write_csv(run / "summary.csv", summaries)
                    write_json(status_path, state)
    except BaseException as error:
        write_json(status_path, state | {"status": "failed", "error": repr(error)})
        raise
    state.pop("active", None)
    write_json(status_path, state | {"status": "complete"})
    if profile == "pilot":
        write_json(run / "full_forecast.json", forecast(summaries, preparation.settings(root, "full"),
                   env["available_ram_bytes"], budget.limit, budget.reserve))
    return run
