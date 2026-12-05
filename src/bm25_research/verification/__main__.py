import argparse
import csv
import itertools
import json
from math import isclose, isfinite
from pathlib import Path
import random

import numpy as np

from bm25_research import datasets, experiments, preparation
from bm25_research.algorithms import METHODS
from bm25_research.evaluation import METRICS
from bm25_research.util import digest, fingerprint, read_json, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def reference_metrics(docs, labels):
    """Scalar cross-check: pad to 100 and evaluate the binary judgment vector."""
    rel = sum(labels.values())
    hits = [i for i, d in enumerate(docs, 1) if labels.get(d) == 1]
    top = [i for i in hits if i <= 10]
    discount = lambda i: 1 / np.log2(i + 1)
    return (
        sum(map(discount, top)) / sum(map(discount, range(1, min(rel, 10) + 1))),
        len(top) / 10, len(top) / rel, len(hits) / rel,
        1 / top[0] if top else 0., sum(j / i for j, i in enumerate(top, 1)) / rel,
    )


def verify_ranks(directory, method, ids, qrels):
    values = {}
    with (directory / "scores.csv").open(encoding="utf-8", newline="") as scores, \
         (directory / "ranking.trec").open(encoding="utf-8") as trec:
        paired = zip(csv.DictReader(scores), trec, strict=True)
        for q, group in itertools.groupby(paired, lambda p: p[0]["query_id"]):
            require(q in qrels and q not in values, f"Unexpected or repeated query group: {q}")
            documents, seen, prev = [], set(), None
            for r, (item, line) in enumerate(group, 1):
                doc, score = item["doc_id"], float(item["score"])
                require(r <= 100 and int(item["rank"]) == r and doc in ids and doc not in seen,
                        f"Invalid ranking record for {q} at rank {r}")
                require(line.split() == [q, "Q0", doc, str(r), str(101 - r), method],
                        f"TREC and score file disagree for {q} at rank {r}")
                current = -score, doc
                require(isfinite(score) and (prev is None or prev <= current), f"Invalid ranking order for {q}")
                prev = current
                seen.add(doc)
                documents.append(doc)
            require(len(documents) == 100, f"Truncated ranking for {q}")
            values[q] = reference_metrics(documents, qrels[q])
    require(values.keys() == qrels.keys(), "Query set of rankings differs from dev")
    return values


def verify_configuration(directory, row, ids, queries, qrels, chosen):
    method = row["algorithm"]
    require(experiments.load_completed(directory, row["key"]) == row, "Missing or inconsistent artifacts")
    require(row["queries"] == len(queries) and row["preprocessing"] == chosen["preprocessing"]
            and row["params"] == chosen["params"][method], "Configuration differs from frozen pilot policy")
    metrics = verify_ranks(directory, method, ids, qrels)
    with (directory / "per_query.csv").open(encoding="utf-8", newline="") as file:
        seen = set()
        for record in csv.DictReader(file):
            q = record["query_id"]
            require(q in metrics and q not in seen, f"Duplicate or unexpected metric query {q}")
            require(all(close(float(record[m]), ref) for m, ref in zip(METRICS, metrics[q], strict=True)),
                    f"Incorrect per-query metric for {q}")
            seen.add(q)
        require(seen == queries.keys(), "Missing per-query metrics")
    for m, vals in zip(METRICS, zip(*metrics.values(), strict=True), strict=True):
        require(close(row[m], sum(vals) / len(vals)), f"Invalid aggregate {m}")
    expected_order = []
    for rep in range(experiments.REPEATS):
        order = list(queries)
        random.Random(row["seed"] + 65537 * rep).shuffle(order)
        modes = ("search", "end_to_end") if rep % 2 == 0 else ("end_to_end", "search")
        expected_order.extend((q, rep + 1, mode) for mode in modes for q in order)
    timings = []
    with (directory / "latencies.csv").open(encoding="utf-8", newline="") as file:
        for item, expected in zip(csv.DictReader(file), expected_order, strict=True):
            q, rep, mode, ms = item["query_id"], int(item["repeat"]), item["mode"], float(item["ms"])
            require((q, rep, mode) == expected and isfinite(ms) and ms > 0, "Invalid repeat or query latency")
            timings.append({"mode": mode, "ms": ms})
    for mode in ("search", "end_to_end"):
        for key, value in experiments._latency_summary(timings, mode).items():
            require(close(row[key], value), f"Invalid aggregate {key}")
    for key in ("build_s", "preprocessing_s", "model_prepare_s", "load_s", "elapsed_s"):
        require(isfinite(row[key]) and row[key] >= 0, f"Invalid {key}")
    require(0 < row["peak_rss_bytes"] <= 10 * 1024**3, "RSS exceeds experiment limit")
    require(row["index_bytes"] == row["shared_index_bytes"] + (directory / "model.npz").stat().st_size,
            "Invalid total index size")


def verify(root, run, allow_partial=False):
    state, rows = (read_json(run / name) for name in ("status.json", "summary.json"))
    require(state["profile"] == "full", "Verifier expects a full experiment")
    require(state["revision"] == experiments.revision(), "Engine revision differs from archived run")
    full_sizes, full_seeds = (20000, 50000, 100000, 200000, 500000), (42, 123, 2026)
    expected = set(itertools.product(full_seeds, full_sizes, METHODS))
    by_key = {(r["seed"], r["size"], r["algorithm"]): r for r in rows}
    require(len(by_key) == len(rows) and by_key.keys() <= expected, "Duplicate or unexpected configurations")
    complete = state["status"] == "complete"
    if complete or not allow_partial:
        require(complete and by_key.keys() == expected and state["completed"] == state["expected"] == 105,
                "Full is not complete (105 configurations required)")
    summary = run / "summary.csv"
    if complete:
        with summary.open(encoding="utf-8", newline="") as file:
            for item, record in zip(csv.DictReader(file), rows, strict=True):
                require(all(item.get(k) == str(v) for k, v in record.items()), "Summary CSV differs from JSON")
    subset = root / state["subset_path"]
    raw = root / "data/raw/miracl-ru"
    sources = datasets.splits(raw)
    train, train_qrels = experiments.samples(subset, "tune")
    dev, qrels = experiments.samples(subset, "evaluate")
    frozen_train = datasets.select_queries(sources["train"][0], 300, 42)
    require(len(dev) == 1252 and (dev, qrels) == sources["dev"], "Full does not use all original dev topics/qrels")
    require(list(train) == frozen_train and not train.keys() & dev.keys() and
            all((train[q], train_qrels[q]) == (sources["train"][0][q], sources["train"][1][q]) for q in train),
            "Train is not the independent fixed sample")
    pilot = root / read_json(root / "results/pilot/latest.json")["path"]
    chosen = read_json(run / "chosen.json")
    require(chosen == read_json(pilot / "chosen.json"), "Full parameters not identical to pilot")
    pilot_state = read_json(pilot / "status.json")
    pilot_tune, pilot_qrels = experiments.samples(root / pilot_state["subset_path"], "tune")
    require((pilot_tune, pilot_qrels) == (train, train_qrels) and chosen["n_queries"] == 300
            and chosen["tuning_size"] == 50000 and chosen["subset"] == pilot_state["subset"]["key"]
            and pilot_state["status"] == "complete", "Tuning does not match fixed train")
    morphology = [r for r in chosen["trials"] if r["stage"] == "morphology"]
    require(len(morphology) == 3 and max(morphology, key=lambda x: x["ndcg@10"])["preprocessing"]
            == chosen["preprocessing"], "Frozen morphology differs from train winner")
    for method in METHODS:
        trials = [r for r in chosen["trials"] if r["stage"] == "parameters" and r["algorithm"] == method]
        require(trials and all(r["preprocessing"] == chosen["preprocessing"] for r in trials)
                and max(trials, key=lambda x: x["ndcg@10"])["params"] == chosen["params"][method],
                f"Frozen hyperparameters differ from train winner for {method}")
    required = {d for query in (*qrels.values(), *train_qrels.values()) for d in query}
    ordered_required = sorted(required)
    raw_manifest = read_json(raw / "manifest.json")
    for repo in raw_manifest:
        for record in raw_manifest[repo]["files"]:
            require(digest(raw / repo / record["path"]) == record["sha256"],
                    f"Input checksum mismatch: {record['path']}")
    parameters_checked = set()
    for seed in full_seeds:
        all_ids = read_json(subset / f"docs-{seed}.json")
        require(len(all_ids) == len(set(all_ids)) == max(full_sizes)
                and all_ids[:len(required)] == ordered_required, f"Invalid nested manifest for seed {seed}")
        priorities = [(-datasets.priority(d, seed), d) for d in all_ids[len(required):]]
        require(all(a > b for a, b in zip(priorities, priorities[1:])), "Non-reproducible sample ordering")
        for size in full_sizes:
            group = [by_key[seed, size, m] for m in METHODS if (seed, size, m) in by_key]
            if not group:
                continue
            ids = all_ids[:size]
            id_set = set(ids)
            key = fingerprint([1, state["subset"]["key"], seed, size, chosen["preprocessing"], state["revision"]])
            index = root / "indexes" / key[:20]
            metadata = read_json(index / "metadata.json")
            require(metadata["n"] == size and metadata["v"] > 0, "Incorrect index metadata")
            with (index / "ids.jsonl").open(encoding="utf-8") as file:
                require(all(json.loads(line) == doc for line, doc in zip(file, ids, strict=True)), "Index/manifest order mismatch")
            for r in group:
                method = r["algorithm"]
                directory = run / f"{seed}-{size}-{method}"
                print(f"Verify {seed} {size} {method}", flush=True)
                require(r["index_key"] == key, "Configuration uses the wrong index")
                try:
                    verify_configuration(directory, r, id_set, dev, qrels, chosen)
                    with np.load(directory / "model.npz", allow_pickle=False) as arrays:
                        names = {"idf", "doc_norm"} if method == "tfidf" else {"idf", "k"} if method in ("bm25adpt", "bm25t") else {"idf"}
                        require(set(arrays.files) == names, "Invalid saved model state")
                        for name in names:
                            values = arrays[name]
                            require(values.shape == (size if name == "doc_norm" else metadata["v"],)
                                    and np.isfinite(values).all(), f"Invalid saved model array {name}")
                            if name == "k":
                                require(np.all(values > 0), "Non-positive term saturation")
                    parameters_checked.add(method)
                except (ValueError, OSError) as exc:
                    raise ValueError(f"{directory.name}: {exc}") from exc
    result = {"status": "verified" if complete else "verified_partial", "configs": len(by_key),
              "run": run.name, "expected": len(expected), "queries": len(dev), "train": len(train),
              "judged_documents_pinned": len(required), "seeds": full_seeds, "sizes": full_sizes,
              "methods": sorted(parameters_checked), "source_files": sum(len(x["files"]) for x in raw_manifest.values())}
    write_json(run / ("verification.json" if complete else "verification_partial.json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Independent verification of archived MIRACL full results")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    run = args.run or args.root / read_json(args.root / "results/full/latest.json")["path"]
    print(verify(args.root, run, args.allow_partial))


if __name__ == "__main__":
    main()
