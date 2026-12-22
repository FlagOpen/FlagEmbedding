import json

from FlagEmbedding.evaluation.mkqa.evaluator import MKQAEvaluator


class LocalQA:
    def check_splits(self, splits, **kwargs):
        return splits

    def load_corpus(self, **kwargs):
        return {
            "distractor": {"title": "Berlin", "text": "The capital of Germany."},
            "relevant": {"title": "Paris", "text": "The capital of France."},
        }

    def load_queries(self, **kwargs):
        return {"q1": "What is the capital of France?"}

    def load_qrels(self, **kwargs):
        return {"q1": ["Paris"]}


class CachedRanking:
    def __init__(self, name):
        self.name = name
        self.ranking_calls = 0

    def __str__(self):
        return self.name

    def __call__(self, **kwargs):
        self.ranking_calls += 1
        return {"q1": {"distractor": 0.9, "relevant": 0.8}}

    def stop_multi_process_pool(self):
        pass


def test_new_cutoff_rescores_cached_retrieval_and_reranking(tmp_path):
    evaluator = MKQAEvaluator(eval_name="mkqa", data_loader=LocalQA())
    retriever = CachedRanking("dense")
    reranker = CachedRanking("reranker")
    options = dict(splits=["test"], search_results_save_dir=tmp_path, retriever=retriever, reranker=reranker)

    def saved_scores(stage):
        return json.loads((tmp_path / "dense" / stage / "EVAL" / "eval_results.json").read_text())

    evaluator(k_values=[1], **options)
    for stage in ("NoReranker", "reranker"):
        assert saved_scores(stage) == {"test": {"qa_recall_at_1": 0.0}}

    evaluator(k_values=[1, 2], **options)
    for stage in ("NoReranker", "reranker"):
        assert saved_scores(stage) == {"test": {"qa_recall_at_1": 0.0, "qa_recall_at_2": 1.0}}
    assert (retriever.ranking_calls, reranker.ranking_calls) == (1, 1)

    evaluator(k_values=[2], **options)
    for stage in ("NoReranker", "reranker"):
        assert saved_scores(stage) == {"test": {"qa_recall_at_2": 1.0}}
    assert (retriever.ranking_calls, reranker.ranking_calls) == (1, 1)
