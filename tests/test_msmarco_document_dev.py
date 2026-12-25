import gzip
import json
from pathlib import Path

import pytest

pytest.importorskip("faiss")
pytest.importorskip("pytrec_eval")

from FlagEmbedding.evaluation.msmarco import MSMARCOEvalDataLoader


@pytest.mark.parametrize("save", [True, False])
def test_document_dev_loading(tmp_path, monkeypatch, save):
    base = "https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/"
    archives = {
        base + "msmarco-docdev-queries.tsv.gz": gzip.compress(
            b"1\tfirst query\n2\tsecond query\n3\tunjudged query\n"
        ),
        base + "msmarco-docdev-qrels.tsv.gz": gzip.compress(
            b"1\t0\tD10\t1\n1\t0\tD11\t0\n2 0 D20 1\n"
        ),
    }
    dataset_dir = tmp_path / "dataset"
    loader = MSMARCOEvalDataLoader(
        "msmarco", cache_dir=str(tmp_path), dataset_dir=str(dataset_dir) if save else None
    )

    def download_gz(url, save_dir):
        path = Path(save_dir) / Path(url).stem
        path.write_bytes(gzip.decompress(archives[url]))
        return str(path)

    monkeypatch.setattr(loader, "_download_gz_file", download_gz)
    monkeypatch.setattr(loader, "_download_file", lambda *args: pytest.fail("Expected a gzip download"))

    assert dict(loader.load_queries("document", "dev")) == {"1": "first query", "2": "second query"}
    if not save:
        assert dict(loader.load_qrels("document", "dev")) == {"1": {"D10": 1, "D11": 0}, "2": {"D20": 1}}
        assert not dataset_dir.exists()
        return

    def read_jsonl(name):
        path = dataset_dir / "document" / name
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert read_jsonl("dev_queries.jsonl") == [
        {"id": "1", "text": "first query"},
        {"id": "2", "text": "second query"},
    ]
    assert read_jsonl("dev_qrels.jsonl") == [
        {"qid": "1", "docid": "D10", "relevance": 1},
        {"qid": "1", "docid": "D11", "relevance": 0},
        {"qid": "2", "docid": "D20", "relevance": 1},
    ]
