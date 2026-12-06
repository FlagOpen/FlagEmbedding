"""Regression tests for the dense retriever's corpus embedding cache."""

import numpy as np
import pytest

from FlagEmbedding.abc.evaluation import EvalDenseRetriever


class FixedEmbedder:
    def __init__(self):
        self.corpus_calls = []

    def encode_corpus(self, texts, **kwargs):
        self.corpus_calls.append(list(texts))
        vectors = [[1, 0] if text == "alpha" else [0, 1] for text in texts]
        return {"dense_vecs": np.asarray(vectors, dtype=np.float32)}

    def encode_queries(self, texts, **kwargs):
        return np.asarray([[1, 0] for _ in texts], dtype=np.float32)


@pytest.fixture
def corpus():
    return {"a": {"text": "alpha"}, "b": {"text": "beta"}}


def test_reordered_corpus_does_not_swap_document_ids(tmp_path, corpus):
    embedder = FixedEmbedder()
    retriever = EvalDenseRetriever(embedder, search_top_k=1)
    queries = {"q": "alpha"}

    assert retriever(corpus, queries, tmp_path) == {"q": {"a": 1.0}}

    reordered = {"b": corpus["b"], "a": corpus["a"]}
    assert retriever(reordered, queries, tmp_path) == {"q": {"a": 1.0}}
    assert retriever(reordered, queries, tmp_path) == {"q": {"a": 1.0}}
    assert len(embedder.corpus_calls) == 2


def test_unchanged_corpus_reuses_cache_unless_overwrite_is_requested(tmp_path, corpus):
    embedder = FixedEmbedder()
    retriever = EvalDenseRetriever(embedder, search_top_k=1)
    queries = {"q": "alpha"}

    expected = {"q": {"a": 1.0}}
    assert retriever(corpus, queries, tmp_path) == expected
    assert retriever(corpus, queries, tmp_path) == expected
    assert len(embedder.corpus_calls) == 1

    overwrite = EvalDenseRetriever(embedder, search_top_k=1, overwrite=True)
    assert overwrite(corpus, queries, tmp_path) == expected
    assert len(embedder.corpus_calls) == 2


def test_changed_text_with_same_ids_invalidates_cache(tmp_path, corpus):
    retriever = EvalDenseRetriever(FixedEmbedder(), search_top_k=1)
    queries = {"q": "alpha"}

    assert retriever(corpus, queries, tmp_path) == {"q": {"a": 1.0}}
    edited = {"a": {"text": "beta"}, "b": {"text": "alpha"}}
    assert retriever(edited, queries, tmp_path) == {"q": {"b": 1.0}}


def test_legacy_cache_without_corpus_identity_is_not_reused(tmp_path, corpus):
    np.save(tmp_path / "doc.npy", np.asarray([[0, 1], [1, 0]], dtype=np.float32))
    embedder = FixedEmbedder()
    retriever = EvalDenseRetriever(embedder, search_top_k=1)

    assert retriever(corpus, {"q": "alpha"}, tmp_path) == {"q": {"a": 1.0}}
    assert len(embedder.corpus_calls) == 1
