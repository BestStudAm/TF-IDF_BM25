import json
import sqlite3
import tomllib
from collections import Counter
from contextlib import closing
from time import perf_counter_ns

from . import datasets
from .preprocessing import Preprocessor
from .util import fingerprint, read_json, write_json


def settings(root, profile):
    with (root / "configs" / "profiles.toml").open("rb") as f:
        return tomllib.load(f)[profile]


def prepare(root, raw, profile, budget):
    cfg = settings(root, profile)
    key = fingerprint([1, datasets.CORPUS, datasets.LABELS, profile, cfg])
    folder = root / "data" / "subsets" / profile / key[:16]
    meta = folder / "manifest.json"
    if meta.exists():
        return folder, read_json(meta)
    shards = datasets.shard_paths(raw)
    stats = datasets.splits(raw)
    train_q, train_r = stats["train"]
    dev_q, dev_r = stats["dev"]
    train_order = datasets.select_queries(train_q, len(train_q), 42)
    if profile == "smoke":
        train_ids = train_order[400:400 + cfg["train"]]
        start_eval = 400 + cfg["train"]
        eval_ids = train_order[start_eval:start_eval + cfg["validation"]]
        eval_q, eval_r = train_q, train_r
    elif profile == "pilot":
        train_ids = train_order[:cfg["train"]]
        eval_ids = train_order[cfg["train"]:cfg["train"] + cfg["validation"]]
        eval_q, eval_r = train_q, train_r
    else:
        train_ids = train_order[:cfg["train"]]
        eval_ids = sorted(dev_q)
        eval_q, eval_r = dev_q, dev_r
    if not train_ids or not eval_ids or set(train_ids) & set(eval_ids):
        raise ValueError("Invalid train/evaluation split")
    positives = {d for labels, qids in ((train_r, train_ids), (eval_r, eval_ids))
                 for q in qids for d, g in labels[q].items() if g > 0}
    judged = {d for labels, qids in ((train_r, train_ids), (eval_r, eval_ids))
              for q in qids for d in labels[q]}
    requested = sorted(set(cfg["sizes"]))
    required = judged if len(judged) <= max(requested[0], len(positives)) else positives
    sizes = [max(n, len(required)) for n in requested]
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter_ns()
    orders = datasets.nested_order(datasets.documents(shards), required, max(sizes), cfg["seeds"], budget.check)
    datasets.materialize(datasets.documents(shards), orders, folder, budget.check)
    all_sets = {}
    for label, queries, qrels, qids in (("tune", train_q, train_r, train_ids), ("evaluate", eval_q, eval_r, eval_ids)):
        all_sets[label] = {"queries": [{"query_id": q, "query_text": queries[q]} for q in qids],
                           "qrels": [{"query_id": q, "doc_id": d, "relevance": g}
                                     for q in qids for d, g in sorted(qrels[q].items())]}
    write_json(folder / "queries.json", all_sets)
    manifest = {"key": key, "profile": profile, "seeds": cfg["seeds"], "sizes": sorted(set(sizes)),
                "requested_sizes": requested, "pinned_positives": len(positives),
                "pinned_documents": len(required), "all_judgments_pinned": required == judged,
                "selection_s": (perf_counter_ns() - start) / 1e9}
    write_json(meta, manifest)
    return folder, manifest


def _batches(items, size=400):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _lookup(db, table, ids):
    placeholders = ",".join("?" for _ in ids)
    return {row[0]: row[1:] for row in db.execute(f"SELECT * FROM {table} WHERE doc_id IN ({placeholders})", ids)}


def tokens(root, folder, seed, size, profile, budget):
    """Cache two sparse term-count maps per document and preprocessing profile."""
    cache = root / "data" / "processed" / f"miracl-ru-v1-{datasets.CORPUS[1][:10]}-{profile}.sqlite"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ids = read_json(folder / f"docs-{seed}.json")[:size]
    if len(ids) != size:
        raise ValueError("Incomplete subset")
    n_misses = 0
    start = perf_counter_ns()
    preprocess = None
    with closing(sqlite3.connect(cache)) as out, closing(sqlite3.connect(folder / "documents.sqlite")) as db:
        out.execute("CREATE TABLE IF NOT EXISTS tokens (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL) WITHOUT ROWID")
        for batch in _batches(ids):
            budget.check()
            cached = _lookup(out, "tokens", batch)
            missing = [doc_id for doc_id in batch if doc_id not in cached]
            if not missing:
                continue
            if preprocess is None:
                preprocess = Preprocessor(profile)
            values = _lookup(db, "docs", missing)
            with out:
                out.executemany("INSERT INTO tokens VALUES (?, ?, ?)", (
                    (doc_id, *(json.dumps(Counter(preprocess(field)), ensure_ascii=False, separators=(",", ":"))
                               for field in values[doc_id]))
                    for doc_id in missing
                ))
            n_misses += len(missing)
    seconds = (perf_counter_ns() - start) / 1e9

    def rows():
        with closing(sqlite3.connect(cache)) as db:
            for batch in _batches(ids):
                values = _lookup(db, "tokens", batch)
                for doc_id in batch:
                    yield doc_id, *(json.loads(field) for field in values[doc_id])

    return rows, seconds, n_misses
