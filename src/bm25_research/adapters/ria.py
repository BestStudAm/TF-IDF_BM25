import io
import json
import zipfile
from pathlib import Path

from ..datasets import HOST, _download, _request, _valid_id
from ..util import read_json, write_json


REPO = "ai-forever/ria-news-retrieval"
REVISION = "50baa92fa5e27209f7964f38e9b262f1ab8d780a"
FILES = {"data/corpus.jsonl.zip", "data/queries.jsonl", "data/test.jsonl", "README.md"}


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "manifest.json"
    if path.exists():
        manifest = read_json(path)
    else:
        base = f"{HOST}/api/datasets/{REPO}/tree/{REVISION}"
        with _request(f"{base}?recursive=true") as response:
            entries = {item["path"]: item for item in json.load(response) if item["type"] == "file"}
        manifest = {"revision": REVISION, "license": "Not declared in pinned dataset card",
                    "source": f"{HOST}/datasets/{REPO}", "files": [entries[f] for f in sorted(FILES)]}
    if manifest["revision"] != REVISION or {r["path"] for r in manifest["files"]} != FILES:
        raise ValueError("Unexpected RIA dataset manifest")
    for row in manifest["files"]:
        row["url"] = f"{HOST}/datasets/{REPO}/resolve/{REVISION}/{row['path']}"
        row["sha256"] = _download(raw / row["path"], row)
        write_json(path, manifest)
    return manifest


def documents(path):
    with zipfile.ZipFile(path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir() and Path(item.filename).name == "corpus.jsonl"]
        if len(members) != 1:
            raise ValueError("RIA archive must contain one corpus.jsonl")
        # Read member directly; never extract to an archive-specified filesystem path.
        with io.TextIOWrapper(archive.open(members[0]), encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                doc_id, title, text = row["_id"], row.get("title", ""), row["text"]
                if not _valid_id(doc_id) or not isinstance(title, str) or not isinstance(text, str):
                    raise ValueError(f"Invalid RIA document {doc_id!r}")
                yield doc_id, title, text


def _queries_and_qrels(raw):
    queries, qrels = {}, {}
    with (raw / "data/queries.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            q, text = row["_id"], row["text"]
            if not _valid_id(q) or not isinstance(text, str) or not text.strip() or q in queries:
                raise ValueError(f"Invalid RIA query {q!r}")
            queries[q] = text
    with (raw / "data/test.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            q, d, g = row["query-id"], row["corpus-id"], row["score"]
            if q not in queries or not _valid_id(d) or type(g) is not int or g not in (0, 1) or (q, d) in qrels:
                raise ValueError(f"Invalid RIA judgment {(q, d)!r}")
            qrels[q, d] = g
    if set(queries) != {q for (q, _), g in qrels.items() if g > 0}:
        raise ValueError("Some RIA queries have no positives")
    return queries, qrels


def prepare(raw, processed, check=lambda: None):
    manifest_path = processed / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["revision"] == REVISION:
            return manifest
        raise ValueError("Unexpected RIA processed revision")
    queries, qrels = _queries_and_qrels(raw)
    processed.mkdir(parents=True, exist_ok=True)
    temp = processed / "documents.jsonl.part"
    seen = set()
    n_title = 0
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        for doc_id, title, text in documents(raw / "data/corpus.jsonl.zip"):
            if len(seen) % 4096 == 0:
                check()
            if doc_id in seen:
                raise ValueError(f"Duplicate RIA document ID {doc_id}")
            seen.add(doc_id)
            n_title += bool(title.strip())
            out.write(json.dumps({"doc_id": doc_id, "title": title, "text": text}, ensure_ascii=False) + "\n")
    if not {d for _, d in qrels} <= seen:
        raise ValueError("RIA assessments reference unknown documents")
    for name, rows in (
        ("queries", (dict(query_id=q, query_text=t) for q, t in queries.items())),
        ("qrels", (dict(query_id=q, doc_id=d, relevance=g) for (q, d), g in qrels.items())),
    ):
        with (processed / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(processed / "documents.jsonl")
    summary = {"revision": REVISION, "documents": len(seen), "queries": len(queries),
               "documents_with_titles": n_title, "independent_train_split": False,
               "status": "normalized_only_not_benchmarked"}
    write_json(manifest_path, summary)
    return summary
