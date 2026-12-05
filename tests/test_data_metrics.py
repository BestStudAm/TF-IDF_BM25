import gzip
import json
from math import log2

import pytest

from bm25_research.datasets import documents, materialize, nested_order, splits
from bm25_research.evaluation import paired_interval, per_query
from bm25_research.preprocessing import Preprocessor


def test_preprocessor():
    assert Preprocessor()("Ёлка, Е\u0308ЛКА; Win11 № ２０––NLP_2") == [
        "елка", "елка", "win11", "no", "20", "nlp", "2"]
    assert Preprocessor(fold_yo=False, stop_words=True)("На ёлке и снег") == ["ёлке", "снег"]
    assert Preprocessor("stem")("кошками кошка") == ["кошк", "кошк"]
    assert Preprocessor("lemma")("кошками кошка") == ["кошка", "кошка"]


def test_stream_and_reservoir(tmp_path):
    path = tmp_path / "sample.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        for i in range(100):
            file.write(json.dumps({"docid": str(i), "title": "", "text": "пассаж"}) + "\n")
    required = {"3", "7", "99"}
    orders = nested_order(documents([path]), required, 20, [42, 123])
    reverse = nested_order(reversed(list(documents([path]))), required, 20, [42, 123])
    assert orders == reverse
    assert orders[42] != orders[123]
    assert all(required <= set(order[:4]) and len(set(order)) == 20 for order in orders.values())
    assert orders[42][:10] == nested_order(documents([path]), required, 10, [42])[42]
    materialize(documents([path]), orders, tmp_path / "out")
    with pytest.raises(ValueError, match="Missing"):
        nested_order(documents([path]), {"nonexistent"}, 10, [42])
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.write('{"docid":"x","title":null,"text":""}\n')
    with pytest.raises(ValueError, match="Invalid record"):
        list(documents([path]))


def test_query_split_validation(tmp_path):
    base = tmp_path / "miracl" / "miracl-v1.0-ru"
    for category in ("topics", "qrels"):
        (base / category).mkdir(parents=True)
    for split, q in (("train", "t"), ("dev", "d")):
        (base / "topics" / f"topics.miracl-v1.0-ru-{split}.tsv").write_text(f"{q}\tЧто?\n", encoding="utf-8")
        (base / "qrels" / f"qrels.miracl-v1.0-ru-{split}.tsv").write_text(f"{q} Q0 p 1\n", encoding="utf-8")
    assert set(splits(tmp_path)) == {"train", "dev"}
    (base / "topics/topics.miracl-v1.0-ru-dev.tsv").write_text("t\tЧто?\n", encoding="utf-8")
    (base / "qrels/qrels.miracl-v1.0-ru-dev.tsv").write_text("t Q0 p 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        splits(tmp_path)


def test_metrics_trec_cutoff_conventions():
    result = per_query(["unknown", "a", "no", "b"], {"a": 1, "b": 1, "c": 1, "no": 0})
    assert result["ndcg@10"] == pytest.approx((1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3) + .5))
    assert result["p@10"] == .2
    assert result["recall@10"] == result["recall@100"] == 2 / 3
    assert result["mrr@10"] == .5
    assert result["map@10"] == 1 / 3
    assert all(g == 0 for g in per_query([], {"a": 1}).values())
    assert paired_interval({"q": .5}, {"q": .2}, samples=20) == pytest.approx((.3, .3))
