import json
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from FlagEmbedding.utils.mining import parse_mining_record


@pytest.mark.parametrize(("passages", "expected"), [
    ({"pos": "첫 번째 문서"}, {"pos": ["첫 번째 문서"]}),
    ({"pos": ["첫 번째 문서"], "neg": "두 번째 문서"}, {"pos": ["첫 번째 문서"], "neg": ["두 번째 문서"]}),
    ({"pos": ["첫 번째 문서", "세 번째 문서"], "neg": []}, {"pos": ["첫 번째 문서", "세 번째 문서"], "neg": []}),
])
def test_mining_record_preserves_complete_passages(passages, expected):
    record = {"query": "질문", "id": "example", **passages}
    parsed = parse_mining_record(json.dumps(record, ensure_ascii=False))
    assert parsed == {"query": "질문", "id": "example", **expected}


def test_mining_candidate_with_title_and_text():
    candidate = {"title": "Title", "text": "A candidate document"}
    assert parse_mining_record(json.dumps(candidate)) == candidate


@pytest.mark.parametrize("miner", ["hn_mine", "hn_mine_nv"])
def test_miners_index_passages_and_write_training_lists(tmp_path, miner):
    pytest.importorskip("faiss")
    mine = import_module(f"scripts.{miner}").find_knn_neg
    rows = [
        {"query": "First question", "pos": "First passage", "neg": "Other passage"},
        {"query": "Second question", "pos": ["Second passage"]},
    ]
    source, result = tmp_path / "pairs.jsonl", tmp_path / "mined.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    vectors = {
        "First question": [1, 0], "First passage": [1, 0],
        "Second question": [0, 1], "Second passage": [0, 1], "Other passage": [-1, 0],
    }

    def encode(texts):
        return np.array([vectors[text] for text in texts], dtype=np.float32)

    model = SimpleNamespace(encode=encode, encode_corpus=encode, encode_queries=encode)
    kwargs = {"search_top_k": 3} if miner == "hn_mine_nv" else {}
    mine(model, str(source), str(result), sample_range=(0, 3), negative_number=1, **kwargs)
    output = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
    assert [row["pos"] for row in output] == [["First passage"], ["Second passage"]]
    for row in output:
        assert len(row["neg"]) == 1
        assert row["neg"][0] in {"First passage", "Second passage", "Other passage"} - set(row["pos"])
