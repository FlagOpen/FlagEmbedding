import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
pytest.importorskip("pytrec_eval")

from FlagEmbedding.abc.evaluation.utils import search


@pytest.fixture
def index():
    index = faiss.IndexFlatIP(2)
    index.add(np.eye(2, dtype=np.float32))
    return index


@pytest.mark.parametrize("from_file", [False, True])
def test_search_empty_queries(index, from_file, tmp_path):
    queries = np.empty((0, 2), dtype=np.float32)
    if from_file:
        path = tmp_path / "queries.npy"
        np.save(path, queries)
        scores, indices = search(index, k=3, load_path=str(path))
    else:
        scores, indices = search(index, k=3, query_embeddings=queries)

    assert scores.shape == indices.shape == (0, 3)
    assert scores.dtype == np.float32
    assert indices.dtype == np.int64


@pytest.mark.parametrize("count", [1, 33])
def test_search_matches_faiss(index, count):
    queries = np.column_stack((np.arange(count), np.full(count, 0.5)))
    expected_scores, expected_indices = index.search(queries.astype(np.float32), 2)

    scores, indices = search(index, k=2, query_embeddings=queries)

    assert scores.shape == indices.shape == (count, 2)
    assert scores.dtype == np.float32
    assert indices.dtype == np.int64
    np.testing.assert_array_equal(scores, expected_scores)
    np.testing.assert_array_equal(indices, expected_indices)
