import hashlib
import io
import json
import zipfile

import pytest

from bm25_research import datasets
from bm25_research.adapters import ria


class Response(io.BytesIO):
    def __init__(self, value, status=200, headers=None):
        super().__init__(value)
        self.status = status
        self.headers = headers or {}


@pytest.mark.parametrize("resume_supported", [True, False])
def test_download_resume_and_verified_offline_reuse(tmp_path, monkeypatch, resume_supported):
    path = tmp_path / "asset"
    partial = path.with_suffix(".part")
    data = b"abc123"
    partial.write_bytes(data[:3])
    record = {"size": len(data), "url": "https://example.test/asset",
              "lfs": {"oid": hashlib.sha256(data).hexdigest()}}
    calls = []

    def request(url, **headers):
        calls.append((url, headers))
        return (Response(data[3:], 206, {"Content-Range": "bytes 3-5/6"})
                if resume_supported else Response(data))

    monkeypatch.setattr(datasets, "_request", request)
    assert datasets._download(path, record) == record["lfs"]["oid"]
    assert calls == [(record["url"], {"Range": "bytes=3-"})]
    assert path.read_bytes() == data and not partial.exists()
    assert datasets._download(path, record) == record["lfs"]["oid"] and len(calls) == 1
    path.write_bytes(b"??????")
    with pytest.raises(ValueError, match="checksum"):
        datasets._download(path, record)
    assert path.read_bytes() == b"??????"


def test_ria_normalization_does_not_invent_title(tmp_path):
    source = tmp_path / "raw"
    (source / "data").mkdir(parents=True)
    with zipfile.ZipFile(source / "data/corpus.jsonl.zip", "w") as archive:
        archive.writestr("corpus.jsonl", '{"_id":"d","text":"Текст"}\n')
    (source / "data/queries.jsonl").write_text('{"_id":"q","text":"Запрос"}\n', encoding="utf-8")
    (source / "data/test.jsonl").write_text('{"query-id":"q","corpus-id":"d","score":1}\n', encoding="utf-8")
    out = tmp_path / "processed"
    result = ria.prepare(source, out)
    assert result["documents_with_titles"] == 0
    assert result["status"] == "normalized_only_not_benchmarked"
    assert json.loads((out / "documents.jsonl").read_text(encoding="utf-8")) == {
        "doc_id": "d", "title": "", "text": "Текст"}
