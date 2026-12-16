"""Regression test: LightweightLLMReranker must really default to fp16.

When both ``use_fp16`` and ``use_bf16`` are False the constructor warns that
``use_fp16`` is set to True, so ``self.use_fp16`` has to reflect that.
All model/tokenizer loading is stubbed, nothing is downloaded.
"""

import sys
import types

import pytest
import torch

from FlagEmbedding.inference.reranker.decoder_only import lightweight as lw_mod


class _StubTokenizer:
    padding_side = "left"


class _StubModel(torch.nn.Module):
    pass


@pytest.fixture
def stubbed(monkeypatch):
    fake_gemma = types.ModuleType("FlagEmbedding.inference.reranker.decoder_only.models.gemma_model")

    class CostWiseGemmaForCausalLM:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _StubModel()

    fake_gemma.CostWiseGemmaForCausalLM = CostWiseGemmaForCausalLM
    monkeypatch.setitem(sys.modules, fake_gemma.__name__, fake_gemma)
    monkeypatch.setattr(lw_mod.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer())
    monkeypatch.setattr(lw_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: _StubModel())


def test_lightweight_defaults_to_fp16_when_both_flags_false(stubbed):
    with pytest.warns(UserWarning, match="use_fp16"):
        reranker = lw_mod.LightweightLLMReranker(
            "stub/model", use_fp16=False, use_bf16=False, devices="cpu"
        )
    assert reranker.use_fp16 is True


def test_lightweight_keeps_explicit_bf16(stubbed):
    reranker = lw_mod.LightweightLLMReranker(
        "stub/model", use_fp16=False, use_bf16=True, devices="cpu"
    )
    assert reranker.use_fp16 is False
