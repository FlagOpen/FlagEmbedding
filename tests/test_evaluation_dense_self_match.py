import numpy as np

from FlagEmbedding.abc.evaluation import searcher
from FlagEmbedding.abc.evaluation.utils import evaluate_mrr


class FixedEmbedder:
    def encode_corpus(self, texts, **kwargs):
        return np.array([[3, 0], [2, 1], [1, 2]], dtype=np.float32)

    def encode_queries(self, texts, **kwargs):
        return np.array([[1, 0], [0, 1]], dtype=np.float32)


def test_dense_retrieval_keeps_k_results_after_removing_self_match(monkeypatch):
    corpus = {
        "q1": {"text": "How can I reset my password?"},
        "distractor": {"text": "How can I change my account name?"},
        "duplicate": {"text": "How do I reset a forgotten password?"},
    }
    queries = {
        "q1": "How can I reset my password?",
        "q2": "Where can I change my account name?",
    }
    qrels = {"q1": {"duplicate": 1}, "q2": {"distractor": 1}}

    def exact_search(query_embeddings, faiss_index, k):
        scores = query_embeddings @ faiss_index.T
        ranks = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, ranks, axis=1), ranks

    monkeypatch.setattr(searcher, "index", lambda corpus_embeddings: corpus_embeddings)
    monkeypatch.setattr(searcher, "search", exact_search)
    retriever = searcher.EvalDenseRetriever(FixedEmbedder(), search_top_k=2)

    unfiltered = retriever(corpus, queries, ignore_identical_ids=False)
    filtered = retriever(corpus, queries, ignore_identical_ids=True)

    assert list(unfiltered["q1"]) == ["q1", "distractor"]
    assert list(filtered["q2"]) == list(unfiltered["q2"]) == ["duplicate", "distractor"]
    assert evaluate_mrr(qrels, unfiltered, [2])["MRR@2"] == 0.25
    assert evaluate_mrr(qrels, filtered, [2])["MRR@2"] == 0.5
    assert list(filtered["q1"]) == ["distractor", "duplicate"]
