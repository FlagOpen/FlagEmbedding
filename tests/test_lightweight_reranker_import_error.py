"""
Regression test for the error path of LightweightLLMReranker when the custom
Gemma model code cannot be imported. No model weights are downloaded.
"""

import sys

import pytest

from FlagEmbedding.inference.reranker.decoder_only.lightweight import LightweightLLMReranker

GEMMA_MODEL_MODULE = "FlagEmbedding.inference.reranker.decoder_only.models.gemma_model"


def test_lightweight_reranker_import_failure_exits_with_message(monkeypatch, capsys):
    # A `None` entry in sys.modules makes `from ... import ...` raise ImportError.
    monkeypatch.setitem(sys.modules, GEMMA_MODEL_MODULE, None)

    with pytest.raises(SystemExit):
        LightweightLLMReranker("unused-model-name")

    out = capsys.readouterr().out
    assert "please install transformers==4.46.0" in out
