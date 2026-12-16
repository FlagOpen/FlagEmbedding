"""Regression tests: BaseLLMReranker / LayerWiseLLMReranker must store ``cache_dir``.

``compute_score_single_gpu(use_dataloader=True)`` passes ``cache_dir=self.cache_dir``
to ``DatasetForReranker``; the attribute used to be missing (AttributeError).
All model/tokenizer loading is stubbed, nothing is downloaded.
"""

import pytest
import torch

from FlagEmbedding.inference.reranker.decoder_only import base as base_mod
from FlagEmbedding.inference.reranker.decoder_only import layerwise as layerwise_mod

CACHE_DIR = "some/dir"


class _StubTokenizer:
    bos_token_id = 1
    pad_token_id = 0
    padding_side = "right"
    truncation_side = "right"

    def __call__(self, text, add_special_tokens=False, **kwargs):
        if isinstance(text, str):
            return {"input_ids": [2 + (ord(c) % 5) for c in text] or [2]}
        return {"input_ids": [[2 + (ord(c) % 5) for c in t] or [2] for t in text]}

    def pad(self, encoded_inputs, padding=True, pad_to_multiple_of=None, return_tensors=None, **kwargs):
        ids = encoded_inputs["input_ids"]
        width = max(len(x) for x in ids)
        if pad_to_multiple_of:
            width = (width + pad_to_multiple_of - 1) // pad_to_multiple_of * pad_to_multiple_of
        input_ids = [x + [self.pad_token_id] * (width - len(x)) for x in ids]
        mask = [[1] * len(x) + [0] * (width - len(x)) for x in ids]
        return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(mask)}


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _StubModel(torch.nn.Module):
    def __init__(self, layerwise=False):
        super().__init__()
        self.layerwise = layerwise
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        logits = torch.zeros(*input_ids.shape, 8)
        return _Out([logits] if self.layerwise else logits)


class _Sentinel(Exception):
    pass


def _recorder(store):
    def _fake_dataset(*args, **kwargs):
        store["args"] = args
        store["kwargs"] = kwargs
        raise _Sentinel()

    return _fake_dataset


@pytest.fixture
def base_reranker(monkeypatch):
    monkeypatch.setattr(base_mod.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer())
    monkeypatch.setattr(base_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: _StubModel())
    return base_mod.BaseLLMReranker("stub/model", cache_dir=CACHE_DIR, devices="cpu")


@pytest.fixture
def layerwise_reranker(monkeypatch):
    monkeypatch.setattr(layerwise_mod.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer())
    monkeypatch.setattr(
        layerwise_mod.LayerWiseMiniCPMForCausalLM, "from_pretrained", lambda *a, **k: _StubModel(layerwise=True)
    )
    monkeypatch.setattr(
        layerwise_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: _StubModel(layerwise=True)
    )
    return layerwise_mod.LayerWiseLLMReranker("stub/model", cache_dir=CACHE_DIR, devices="cpu")


def test_base_llm_reranker_stores_cache_dir(base_reranker):
    assert base_reranker.cache_dir == CACHE_DIR


def test_layerwise_llm_reranker_stores_cache_dir(layerwise_reranker):
    assert layerwise_reranker.cache_dir == CACHE_DIR


def test_base_llm_reranker_use_dataloader_passes_cache_dir(base_reranker, monkeypatch):
    seen = {}
    monkeypatch.setattr(base_mod, "DatasetForReranker", _recorder(seen))
    with pytest.raises(_Sentinel):
        base_reranker.compute_score_single_gpu([("q", "p")], use_dataloader=True, device="cpu")
    assert seen["kwargs"]["cache_dir"] == CACHE_DIR


def test_layerwise_llm_reranker_use_dataloader_passes_cache_dir(layerwise_reranker, monkeypatch):
    seen = {}
    monkeypatch.setattr(layerwise_mod, "DatasetForReranker", _recorder(seen))
    with pytest.raises(_Sentinel):
        layerwise_reranker.compute_score_single_gpu([("q", "p")], use_dataloader=True, device="cpu")
    assert seen["kwargs"]["cache_dir"] == CACHE_DIR
