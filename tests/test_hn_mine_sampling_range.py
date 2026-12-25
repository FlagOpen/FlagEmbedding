import json
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("faiss")

from scripts import hn_mine


@pytest.fixture
def mining_inputs(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "output.jsonl"
    # Unique scores make the ranking independent of corpus set ordering.
    record = {"query": "q", "pos": ["211"], "neg": [str(i) for i in range(211)]}
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    model = Mock()
    model.encode.side_effect = lambda docs: np.array(docs, dtype=np.float32).reshape(-1, 1)
    model.encode_queries.return_value = np.ones((1, 1), dtype=np.float32)
    return model, source, output


def test_default_sampling_range(mining_inputs):
    model, source, output = mining_inputs
    hn_mine.find_knn_neg(model, str(source), str(output), negative_number=200)
    assert json.loads(output.read_text())["neg"] == [str(i) for i in range(201, 1, -1)]


@pytest.mark.parametrize("bounds", [[1, 3], (1, 3), "1-3", [0, 3]])
def test_explicit_sampling_range(mining_inputs, bounds):
    model, source, output = mining_inputs
    hn_mine.find_knn_neg(model, str(source), str(output), sample_range=bounds, negative_number=2)
    assert json.loads(output.read_text())["neg"] == ["210", "209"]


def test_cli_sampling_range(mining_inputs, monkeypatch):
    model, source, output = mining_inputs
    monkeypatch.setattr(hn_mine, "load_model", lambda args: model)
    parser = hn_mine.HfArgumentParser((hn_mine.DataArgs, hn_mine.ModelArgs))
    data_args, model_args = parser.parse_args_into_dataclasses([
        "--input_file", str(source),
        "--output_file", str(output),
        "--embedder_name_or_path", "unused",
        "--range_for_sampling", "3-5",
        "--negative_number", "2",
    ])
    hn_mine.main(data_args, model_args)
    assert json.loads(output.read_text())["neg"] == ["208", "207"]


@pytest.mark.parametrize("bounds", [[-1, 3], [2, 2], [4, 2], [1], [1, 2, 3], [0, 2.5], "1-x"])
def test_invalid_range_fails_before_encoding(mining_inputs, bounds):
    model, source, output = mining_inputs
    with pytest.raises(ValueError, match="sample_range"):
        hn_mine.find_knn_neg(model, str(source), str(output), sample_range=bounds)
    model.encode.assert_not_called()
    assert not output.exists()
