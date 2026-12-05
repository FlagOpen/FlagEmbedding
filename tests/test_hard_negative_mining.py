import json

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
from scripts.hn_mine import find_knn_neg


@pytest.fixture(autouse=True)
def single_search_thread():
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    yield
    faiss.omp_set_num_threads(previous)


class FixedEmbeddings:
    def encode(self, passages):
        # Retrieve the query itself, then both known positives, then the negatives.
        order = ["return policy", "return by mail", "return in store", "tracking", "billing"]
        return np.array([[len(order) - order.index(p)] for p in passages], dtype=np.float32)

    def encode_queries(self, queries):
        return np.ones((len(queries), 1), dtype=np.float32)


@pytest.mark.parametrize("rank_window", [[0, 5], [0, 4], [0, 3]])
def test_known_positives_excluded_from_retrieval_and_backfill(tmp_path, rank_window):
    rows = [
        {"query": "return policy", "pos": [positive]}
        for positive in ["return by mail", "return in store"]
    ]
    input_file = tmp_path / "train.jsonl"
    output_file = tmp_path / "mined.jsonl"
    input_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pool = ["return policy", "return by mail", "return in store", "tracking", "billing"]

    find_knn_neg(FixedEmbeddings(), input_file, output_file, pool, rank_window, negative_number=2)

    mined = [json.loads(line) for line in output_file.read_text().splitlines()]
    assert [row["pos"] for row in mined] == [row["pos"] for row in rows]
    for row in mined:
        assert sorted(row["neg"]) == ["billing", "tracking"]


def test_insufficient_eligible_negatives(tmp_path):
    input_file = tmp_path / "train.jsonl"
    input_file.write_text(json.dumps({"query": "return policy", "pos": ["return by mail"]}))
    output_file = tmp_path / "mined.jsonl"
    pool = ["return policy", "return by mail", "tracking"]
    with pytest.raises(ValueError, match="Not enough distinct negatives"):
        find_knn_neg(FixedEmbeddings(), input_file, output_file, pool, [0, 3], negative_number=2)
    assert not output_file.exists()
