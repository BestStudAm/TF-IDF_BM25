"""Pinned MIRACL v1.0 Russian downloads, validation and streaming subsets."""

import gzip
import hashlib
import heapq
import json
import re
import sqlite3
import time
from pathlib import Path
from urllib.request import Request, urlopen

from .util import read_json, write_json


HOST = "https://huggingface.co"
CORPUS = ("miracl-corpus", "d921ec7e349ce0d28daf30b2da9da5ee698bef0d")
LABELS = ("miracl", "5be20db9509754dadad47689368639fcec739c00")
PREFIX = "miracl-v1.0-ru"
SHARDS = {f"miracl-corpus-v1.0-ru/docs-{i}.jsonl.gz" for i in range(20)}
ANNOTATIONS = {
    f"{PREFIX}/{name}/{name}.{PREFIX}-{split}.tsv"
    for split in ("train", "dev") for name in ("topics", "qrels")
}


def _request(url, **headers):
    return urlopen(Request(url, headers={"User-Agent": "bm25-research/0.1", **headers}), timeout=45)


def _hashes(path):
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            sha256.update(chunk)
            git_blob.update(chunk)
    return sha256.hexdigest(), git_blob.hexdigest()


def _verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return None
    sha256, blob = _hashes(path)
    expected = entry.get("lfs", {}).get("oid")
    if (sha256 == expected if expected else blob == entry["oid"]):
        return sha256
    return None


def _download(path, entry):
    existing = _verified(path, entry)
    if existing:
        return existing
    if path.exists():
        raise ValueError(f"Existing file failed checksum (not overwritten): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    if part.exists() and part.stat().st_size == entry["size"]:
        sha = _verified(part, entry)
        if sha:
            part.replace(path)
            return sha
        # Never destroy the failed response: preserve it for inspection.
        part.rename(part.with_name(f"{part.name}.{time.time_ns()}.invalid"))
    offset = part.stat().st_size if part.exists() else 0
    if offset >= entry["size"]:
        raise ValueError(f"Invalid partial length: {part}")
    with _request(entry["url"], **({"Range": f"bytes={offset}-"} if offset else {})) as src:
        if src.status == 206:
            expected_range = f"bytes {offset}-{entry['size'] - 1}/{entry['size']}"
            if src.headers.get("Content-Range") != expected_range:
                raise ValueError(f"Unexpected Content-Range for {path}")
        elif src.status == 200:
            offset = 0  # Server ignored Range; restart cleanly.
        else:
            raise ValueError(f"Unexpected HTTP status {src.status}")
        with part.open("ab" if offset else "wb") as out:
            written = offset
            while chunk := src.read(1024 * 1024):
                written += len(chunk)
                if written > entry["size"]:
                    raise ValueError(f"Oversized response for {path}")
                out.write(chunk)
    sha = _verified(part, entry)
    if not sha:
        raise ValueError(f"Incomplete or invalid response: {part}")
    part.replace(path)
    return sha


def download(raw, annotations_only=False):
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    for repo, rev in (LABELS, CORPUS):
        if annotations_only and repo == CORPUS[0]:
            continue
        prefix, expected = (PREFIX, ANNOTATIONS) if repo == LABELS[0] else ("miracl-corpus-v1.0-ru", SHARDS)
        if repo not in manifest:
            base = f"{HOST}/api/datasets/miracl/{repo}/tree/{rev}"
            with _request(f"{base}/{prefix}?recursive=true") as response:
                files = {entry["path"]: entry for entry in json.load(response) if entry["type"] == "file"}
            if not expected <= files.keys():
                raise ValueError(f"Missing files: {expected - files.keys()}")
            with _request(base) as response:
                card = next(entry for entry in json.load(response) if entry["path"] == "README.md")
            files["README.md"] = card
            records = [files[name] for name in sorted(expected | {"README.md"})]
            for record in records:
                record["url"] = f"{HOST}/datasets/miracl/{repo}/resolve/{rev}/{record['path']}"
            manifest[repo] = {"revision": rev, "files": records}
            write_json(manifest_path, manifest)
        if manifest[repo]["revision"] != rev:
            raise ValueError(f"Unexpected pinned revision for {repo}")
        for record in manifest[repo]["files"]:
            path = raw / repo / record["path"]
            if not record.get("sha256"):
                print(f"Download/verify {repo}/{record['path']}", flush=True)
            record["sha256"] = _download(path, record)
            write_json(manifest_path, manifest)
    write_json(raw / "licenses.json", {
        "MIRACL cards": "Apache-2.0 as declared in the pinned README.md files",
        "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "Wikipedia source and attribution": "https://github.com/project-miracl/miracl#-corpora",
        "repository": "https://github.com/project-miracl/miracl",
    })
    return manifest


def _valid_id(value):
    return isinstance(value, str) and bool(value) and not any(ch.isspace() for ch in value)


def documents(paths):
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line_no, line in enumerate(file, 1):
                row = json.loads(line)
                doc_id, title, text = row["docid"], row["title"], row["text"]
                if not _valid_id(doc_id) or not isinstance(title, str) or not isinstance(text, str):
                    raise ValueError(f"Invalid record at {path}:{line_no}")
                yield doc_id, title, text


def splits(raw):
    base = raw / LABELS[0] / PREFIX
    result = {}
    for split in ("train", "dev"):
        queries, qrels = {}, {}
        with (base / "topics" / f"topics.{PREFIX}-{split}.tsv").open(encoding="utf-8") as f:
            for line in f:
                qid, text = line.rstrip("\r\n").split("\t", 1)
                if not _valid_id(qid) or qid in queries or not text.strip():
                    raise ValueError(f"Invalid or duplicate query: {qid}")
                queries[qid] = text
        with (base / "qrels" / f"qrels.{PREFIX}-{split}.tsv").open(encoding="utf-8") as f:
            for line in f:
                qid, marker, doc_id, relevance = line.split()
                grade = int(relevance)
                if qid not in queries or marker != "Q0" or not _valid_id(doc_id) or grade not in (0, 1):
                    raise ValueError(f"Invalid assessment: {line}")
                labels = qrels.setdefault(qid, {})
                if doc_id in labels:
                    raise ValueError(f"Duplicate judgment: {line}")
                labels[doc_id] = grade
        if queries.keys() != qrels.keys() or any(not any(v.values()) for v in qrels.values()):
            raise ValueError(f"Missing labels or positive documents for {split}")
        result[split] = queries, qrels
    if result["train"][0].keys() & result["dev"][0].keys():
        raise ValueError("Train/dev query IDs overlap")
    return result


def priority(value, seed):
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=16, key=seed.to_bytes(8, "little")).digest(), "big")


def select_queries(queries, count, seed):
    return sorted(queries, key=lambda qid: (priority(qid, seed), qid))[:count]


def nested_order(rows, must_keep, size, seeds, check=lambda: None):
    """Keep bottom-hash IDs; use only O(seeds × size) memory, no texts retained."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or size <= 0:
        raise ValueError("Expected distinct seeds and a positive collection size")
    keys = [seed.to_bytes(8, "little") for seed in seeds]
    required = sorted(must_keep)
    missing = set(required)
    wanted = max(0, size - len(required))
    heaps = [[] for _ in seeds]
    for i, (doc_id, _, _) in enumerate(rows):
        if i % 8192 == 0:
            check()
        if doc_id in must_keep:
            if doc_id not in missing:
                raise ValueError(f"Duplicate required document {doc_id}")
            missing.remove(doc_id)
        elif wanted:
            encoded = doc_id.encode()
            for key, heap in zip(keys, heaps, strict=True):
                rank = -int.from_bytes(hashlib.blake2b(encoded, digest_size=16, key=key).digest(), "big")
                if len(heap) < wanted:
                    heapq.heappush(heap, (rank, doc_id))
                elif (rank, doc_id) > heap[0]:
                    heapq.heapreplace(heap, (rank, doc_id))
    if missing:
        raise ValueError(f"Missing {len(missing)} required documents, e.g. {sorted(missing)[:5]}")
    result = {}
    for seed, heap in zip(seeds, heaps, strict=True):
        order = required + [doc_id for _, doc_id in sorted(heap, reverse=True)]
        if len(heap) != wanted or len(set(order)) != len(order):
            raise ValueError("Insufficient unique documents in sampled corpus")
        result[seed] = order
    return result


def shard_paths(raw):
    base = raw / CORPUS[0]
    manifest = read_json(raw / "manifest.json")
    entries = {entry["path"]: entry for entry in manifest[CORPUS[0]]["files"]}
    paths = [base / f"miracl-corpus-v1.0-ru/docs-{i}.jsonl.gz" for i in range(len(SHARDS))]
    for path in paths:
        entry = entries[path.relative_to(base).as_posix()]
        if not entry.get("sha256") or not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete corpus shard: {path}")
    return paths


def materialize(rows, orders, directory, check=lambda: None):
    """Store the union of selected documents in SQLite; manifests hold ordered IDs."""
    directory.mkdir(parents=True, exist_ok=True)
    want = {doc_id for order in orders.values() for doc_id in order}
    path = directory / "documents.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS docs (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL) WITHOUT ROWID")
        found = set()
        for i, (doc_id, title, text) in enumerate(rows):
            if i % 8192 == 0:
                check()
            if doc_id in want:
                if doc_id in found:
                    raise ValueError(f"Duplicate selected document {doc_id}")
                found.add(doc_id)
                db.execute("INSERT OR REPLACE INTO docs VALUES (?, ?, ?)", (doc_id, title, text))
        if found != want:
            raise ValueError("Cannot materialize all sampled documents")
    for seed, order in orders.items():
        write_json(directory / f"docs-{seed}.json", order)
