"""Supplementary dev analysis: remove title TF from frozen BM25F."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from bm25_research.experiments import samples
from bm25_research.util import MemoryBudget, fingerprint, read_json, write_csv, write_json


def ablate(root, run, budget):
    from bm25_research.algorithms import Ranker
    from bm25_research.evaluation import per_query
    from bm25_research.indexing import Index
    from bm25_research.preprocessing import Preprocessor

    verification = read_json(run / "verification.json")
    if verification["status"] != "verified" or verification["run"] != run.name:
        raise ValueError("A verified full run is required")
    state = read_json(run / "status.json")
    chosen = read_json(run / "chosen.json")
    queries, qrels = samples(root / state["subset_path"], "evaluate")
    preprocessor = Preprocessor(chosen["preprocessing"])
    tokens = {q: preprocessor(text) for q, text in queries.items()}
    extremes = min(verification["sizes"]), max(verification["sizes"])
    base = run / "ablation"
    base.mkdir(exist_ok=True)
    stats = []
    for row in read_json(run / "summary.json"):
        if row["algorithm"] != "bm25f" or row["size"] not in extremes:
            continue
        seed, size = row["seed"], row["size"]
        directory = base / f"{seed}-{size}"
        directory.mkdir(exist_ok=True)
        params = chosen["params"]["bm25f"] | {"w_title": 0.}
        key = fingerprint([1, row["key"], params])
        target = directory / "summary.json"
        if target.exists() and (directory / "per_query.csv").exists():
            saved = read_json(target)
            if saved["key"] == key:
                stats.append(saved)
                continue
        print(f"BM25F title ablation {seed=} {size=}", flush=True)
        start = perf_counter()
        index_path = root / "indexes" / row["index_key"][:20]
        with Index(index_path) as idx:
            # Keep its original IDF over both fields; zero out only title TF.
            ranker = Ranker.load(idx, "bm25f", params, run / f"{seed}-{size}-bm25f" / "model.npz")
            output = []
            for i, (q, preprocessed) in enumerate(tokens.items()):
                if i % 16 == 0:
                    budget.check()
                docs = [d for d, _ in ranker.search(ranker.prepare_query(preprocessed))]
                output.append({"query_id": q, **per_query(docs, qrels[q])})
        with (run / f"{seed}-{size}-bm25f" / "per_query.csv").open(newline="", encoding="utf-8") as file:
            full = {item["query_id"]: float(item["ndcg@10"]) for item in csv.DictReader(file)}
        write_csv(directory / "per_query.csv", output)
        summary = {"key": key, "seed": seed, "size": size, "queries": len(output), "params": params,
                   "ndcg@10_full": sum(full.values()) / len(full),
                   "ndcg@10_without_title": sum(r["ndcg@10"] for r in output) / len(output),
                   "seconds": perf_counter() - start}
        write_json(target, summary)
        stats.append(summary)
    if len(stats) != len(extremes) * len(verification["seeds"]):
        raise ValueError("Incomplete title ablation")
    write_csv(base / "summary.csv", stats)
    write_json(base / "summary.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Quality-only supplementary BM25F title ablation")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    run = args.run or args.root / read_json(args.root / "results/full/latest.json")["path"]
    ablate(args.root, run, MemoryBudget())


if __name__ == "__main__":
    main()
