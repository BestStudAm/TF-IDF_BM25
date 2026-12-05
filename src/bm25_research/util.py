import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import psutil


GIB = 1024**3


def digest(path, algorithm="sha256", prefix=b""):
    h = hashlib.new(algorithm, prefix)
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        except BaseException:
            out.close()
            tmp.unlink()
            raise
    os.replace(tmp, path)


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)


class MemoryBudget:
    def __init__(self, limit=8 * GIB, reserve=GIB):
        self.limit, self.reserve = limit, reserve
        self.process = psutil.Process()
        self.peak = 0

    def check(self, extra=0):
        rss = self.process.memory_info().rss
        available = psutil.virtual_memory().available
        self.peak = max(self.peak, rss)
        if rss + extra > self.limit or available - extra < self.reserve:
            raise MemoryError(
                f"RSS={rss / GIB:.2f} GiB, available={available / GIB:.2f} GiB, "
                f"planned increment={extra / GIB:.2f} GiB"
            )
