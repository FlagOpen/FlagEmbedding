import json
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("test_text", ["pears", "apples"])
def test_query_ids_can_be_reused_across_splits(tmp_path, test_text):
    pytest.importorskip("faiss")
    pytest.importorskip("pytrec_eval")
    from FlagEmbedding.abc.evaluation import AbsEvaluator, EvalDenseRetriever

    texts = {"dev": "apples", "test": test_text}
    loader = Mock()
    loader.check_splits.return_value = list(texts)
    loader.load_corpus.return_value = {name: {"text": name} for name in ("apples", "pears")}
    loader.load_queries.side_effect = lambda split, **kwargs: {"0": texts[split]}
    loader.load_qrels.side_effect = lambda split, **kwargs: {"0": {texts[split]: 1}}

    def encode(batch, **kwargs):
        return np.array([[text == "apples", text == "pears"] for text in batch], dtype=np.float32)

    embedder = Mock()
    embedder.model.config._name_or_path = "fruit"
    embedder.encode_corpus.side_effect = encode
    embedder.encode_queries.side_effect = encode
    evaluator = AbsEvaluator("fruit-search", loader)
    evaluator(
        splits=list(texts),
        search_results_save_dir=str(tmp_path),
        retriever=EvalDenseRetriever(embedder, search_top_k=1),
        k_values=[1],
    )

    directory = tmp_path / "fruit" / "NoReranker"
    metrics = json.loads((directory / "EVAL" / "eval_results.json").read_text())
    for split, text in texts.items():
        _, results = evaluator.load_search_results(str(directory / f"{split}.json"))
        assert results == {"0": {text: 1.0}}
        assert metrics[split]["recall_at_1"] == 1.0
    if test_text == texts["dev"]:
        assert embedder.encode_queries.call_count == 1
