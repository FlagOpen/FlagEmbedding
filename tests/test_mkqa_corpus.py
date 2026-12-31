import json
from unittest.mock import patch

import pytest


def test_mkqa_corpus_is_independent_of_dataset_dir(tmp_path):
    try:
        from FlagEmbedding.evaluation.mkqa.data_loader import MKQAEvalDataLoader
    except ModuleNotFoundError as exc:
        if exc.name in {"faiss", "pytrec_eval"}:
            pytest.skip(f"Missing evaluation dependency: {exc.name}")
        raise

    corpus = [{"_id": 7, "title": "New York", "text": "A Long–Term Study"}]
    with patch("datasets.load_dataset", return_value={"corpus": corpus}):
        direct = MKQAEvalDataLoader("mkqa").load_corpus()
        saved = MKQAEvalDataLoader("mkqa", dataset_dir=str(tmp_path)).load_corpus()

    expected = {"title": "new york", "text": "a long-term study"}
    assert direct["7"] == saved["7"] == expected
    row = json.loads((tmp_path / "corpus.jsonl").read_text(encoding="utf-8"))
    assert row == {"id": "7", **expected}
