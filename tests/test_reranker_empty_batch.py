from unittest.mock import Mock

import pytest

from FlagEmbedding.abc.inference import AbsReranker


@pytest.mark.parametrize("devices", [["cpu"], ["cpu", "cpu"]])
def test_empty_batch_skips_reranking(devices):
    reranker = Mock(spec=AbsReranker, target_devices=devices, pool=None)

    scores = AbsReranker.compute_score(reranker, [])

    assert isinstance(scores, list)
    assert scores == []
    reranker.get_detailed_inputs.assert_not_called()
    reranker.compute_score_single_gpu.assert_not_called()
    reranker.start_multi_process_pool.assert_not_called()
    reranker.encode_multi_process.assert_not_called()
