import json
from unittest.mock import Mock

from FlagEmbedding.abc.evaluation import AbsEvalDataLoader, EvalReranker


class LocalDataLoader(AbsEvalDataLoader):
    def available_splits(self, dataset_name=None):
        return ["test"]


def test_missing_titles_are_not_inserted_into_reranker_input(tmp_path):
    documents = [
        {"id": "a", "title": "Guide", "text": "Introduction"},
        {"id": "b", "text": "Chapter one"},
        {"id": "c", "title": None, "text": "Chapter two"},
    ]
    (tmp_path / "corpus.jsonl").write_text(
        "".join(json.dumps(doc) + "\n" for doc in documents), encoding="utf-8"
    )
    loader = LocalDataLoader("local", dataset_dir=str(tmp_path), cache_dir=str(tmp_path))
    corpus = loader.load_corpus()

    model = Mock()
    model.compute_score.return_value = [0.9, 0.8, 0.7]
    EvalReranker(model)(corpus, {"q": "book"}, {"q": {"a": 3.0, "b": 2.0, "c": 1.0}})

    model.compute_score.assert_called_once_with(
        [("book", "Guide Introduction"), ("book", "Chapter one"), ("book", "Chapter two")]
    )
