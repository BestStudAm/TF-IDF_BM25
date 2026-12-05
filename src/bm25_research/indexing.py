"""Shared two-field inverted index; rows are (doc_id, title counts, text counts)."""

import json
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from .util import read_json, write_json


ARRAYS = ("pointers", "docs", "title", "text", "lengths")


def build_index(path, rows, check=lambda: None):
    """Two passes over a repeatable, ordered token-count stream; write postings directly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = Path(mkdtemp(prefix=f"{path.name}.part-", dir=path.parent))
    try:
        dfs = Counter()
        ids = []
        lengths = []
        for i, (doc_id, title, text) in enumerate(rows()):
            if i % 2048 == 0:
                check()
            ids.append(doc_id)
            lengths.append((sum(title.values()), sum(text.values())))
            dfs.update(title.keys())
            dfs.update(t for t in text if t not in title)
        if not ids or len(ids) != len(set(ids)) or len(ids) >= 2**31:
            raise ValueError("Index requires unique IDs and 1 <= N < 2**31")
        if max(map(max, lengths)) >= 2**32:
            raise ValueError("Field length exceeds uint32 capacity")
        terms = list(dfs)
        pointers = np.empty(len(terms) + 1, dtype=np.int64)
        pointers[0] = 0
        np.cumsum(np.fromiter(dfs.values(), np.int64, len(dfs)), out=pointers[1:])
        del dfs
        vocabulary = {term: i for i, term in enumerate(terms)}
        cursor = pointers[:-1].copy()
        np.save(temporary / "pointers.npy", pointers)
        lengths = np.asarray(lengths, dtype=np.uint32)
        np.save(temporary / "lengths.npy", lengths)
        with ExitStack() as stack:
            postings = {}
            for name in ("docs", "title", "text"):
                array = np.lib.format.open_memmap(
                    temporary / f"{name}.npy", mode="w+", dtype=np.uint32, shape=(int(pointers[-1]),)
                )
                stack.callback(array._mmap.close)
                postings[name] = array
            seen = 0
            for i, (doc_id, title, text) in enumerate(rows()):
                if i % 2048 == 0:
                    check()
                if i >= len(ids) or doc_id != ids[i]:
                    raise ValueError("Input changed between passes")
                keys = title.keys() | text.keys()
                indices = np.fromiter((vocabulary[t] for t in keys), np.intp, len(keys))
                positions = cursor[indices]
                postings["docs"][positions] = i
                postings["title"][positions] = np.fromiter((title.get(t, 0) for t in keys), np.uint32, len(keys))
                postings["text"][positions] = np.fromiter((text.get(t, 0) for t in keys), np.uint32, len(keys))
                cursor[indices] += 1
                seen += 1
            if seen != len(ids) or not np.array_equal(cursor, pointers[1:]):
                raise ValueError("Input changed between passes")
            for array in postings.values():
                array.flush()
        means = lengths.mean(axis=0).tolist()
        write_json(temporary / "metadata.json", {"format": 1, "mean_fields": means, "n": len(ids), "v": len(terms)})
        for name, items in (("ids", ids), ("terms", terms)):
            with (temporary / f"{name}.jsonl").open("w", encoding="utf-8") as file:
                for value in items:
                    file.write(json.dumps(value, ensure_ascii=False) + "\n")
        check()
        temporary.rename(path)
    except BaseException:
        shutil.rmtree(temporary)
        raise


class Index:
    def __init__(self, path):
        self.path = path
        self.metadata = read_json(path / "metadata.json")
        if self.metadata["format"] != 1:
            raise ValueError("Unsupported index format")
        with (path / "ids.jsonl").open(encoding="utf-8") as file:
            self.ids = [json.loads(line) for line in file]
        with (path / "terms.jsonl").open(encoding="utf-8") as file:
            self.vocab = {json.loads(line): i for i, line in enumerate(file)}
        self.tie = np.empty(len(self.ids), dtype=np.intp)
        self.tie[sorted(range(len(self.ids)), key=self.ids.__getitem__)] = np.arange(len(self.ids))
        self.maps = {}
        try:
            for name in ARRAYS:
                self.maps[name] = np.load(path / f"{name}.npy", mmap_mode="r")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for array in self.maps.values():
            array._mmap.close()
        self.maps.clear()

    @property
    def n(self):
        return self.metadata["n"]

    @property
    def v(self):
        return self.metadata["v"]

    @property
    def pointers(self):
        return self.maps["pointers"]

    def posting(self, term):
        sl = slice(*self.pointers[term:term + 2])
        return tuple(self.maps[field][sl] for field in ("docs", "title", "text"))

    def stats(self):
        return {**self.metadata, "postings": int(self.pointers[-1]),
                "bytes": sum(p.stat().st_size for p in self.path.iterdir() if p.is_file())}
