"""Offline regression tests for partially copied BGE-M3 checkpoints."""

from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from FlagEmbedding import BGEM3FlagModel
from FlagEmbedding.finetune.embedder.encoder_only.m3 import EncoderOnlyEmbedderM3Runner


@pytest.fixture
def checkpoint(tmp_path):
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "chair": 4}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", eos_token="[SEP]"
    )
    tokenizer.save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=8, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16
    )
    BertModel(config).save_pretrained(tmp_path)
    return tmp_path


def save_projection(checkpoint, name):
    size = 1 if name == "sparse" else 8
    state = {"weight": torch.zeros(size, 8), "bias": torch.ones(size)}
    torch.save(state, checkpoint / f"{name}_linear.pt")
    return state


@pytest.mark.parametrize("saved,missing", [("sparse", "colbert"), ("colbert", "sparse")])
def test_partial_checkpoint_preserves_available_projection(checkpoint, saved, missing):
    state = save_projection(checkpoint, saved)
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu"], use_fp16=False)
    actual = getattr(model.model, f"{saved}_linear")
    torch.testing.assert_close(actual.state_dict(), state, atol=0, rtol=0)

    result = model.encode(["chair"], return_sparse=saved == "sparse", return_colbert_vecs=saved == "colbert")
    assert result["dense_vecs"].shape == (1, 8)
    if saved == "sparse":
        assert result["lexical_weights"][0]["4"] == 1
    else:
        assert result["colbert_vecs"][0].shape == (2, 8)
    with pytest.raises(ValueError, match=f"{missing}_linear.pt"):
        model.compute_score([("chair", "chair")])


def test_missing_projections_fail_before_worker_dispatch(checkpoint, monkeypatch):
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu", "cpu"], use_fp16=False)
    monkeypatch.setattr(model, "start_multi_process_pool", lambda *args: pytest.fail("launched workers"))
    with pytest.raises(ValueError, match="sparse_linear.pt"):
        model.encode_queries(["chair"], return_sparse=True)
    with pytest.raises(ValueError, match="colbert_linear.pt"):
        model.encode_corpus(["chair"], return_colbert_vecs=True)
    with pytest.raises(ValueError, match="sparse_linear.pt"):
        model.compute_score([("chair", "chair")])


def test_reused_pool_checks_projections_before_enqueueing(checkpoint):
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu"], use_fp16=False)
    queue = Mock()
    queue.put.side_effect = AssertionError("dispatched a request that would kill the worker")
    pool = {"processes": [object()], "input": queue, "output": queue}

    with pytest.raises(ValueError, match="sparse_linear.pt"):
        model.encode_multi_process(["chair"], pool, return_sparse=True)
    with pytest.raises(ValueError, match="colbert_linear.pt"):
        model.encode_multi_process(["chair"], pool, return_colbert_vecs=True)
    with pytest.raises(ValueError, match="sparse_linear.pt"):
        model.compute_score_multi_process([("chair", "chair")], pool)


@pytest.mark.parametrize("devices", [["cpu"], ["cpu", "cpu"]])
def test_empty_scores_need_no_weights_or_workers(checkpoint, devices, monkeypatch):
    model = BGEM3FlagModel(str(checkpoint), devices=devices, use_fp16=False)
    monkeypatch.setattr(model, "start_multi_process_pool", lambda *args: pytest.fail("launched workers"))
    assert model.compute_score([]) == []
    assert model.compute_score_multi_process([], pool={}) == []


@pytest.mark.parametrize("saved", [None, "sparse", "colbert"])
def test_export_only_available_projections(checkpoint, saved):
    state = save_projection(checkpoint, saved) if saved else None
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu"], use_fp16=False)
    destination = checkpoint / "export"
    destination.mkdir()
    # An older export in this directory must not supply a missing projection.
    for name in ("sparse", "colbert"):
        if name != saved:
            save_projection(destination, name)
    model.model.save(destination)
    model.tokenizer.save_pretrained(destination)

    restored = BGEM3FlagModel(str(destination), devices=["cpu"], use_fp16=False)
    for name in ("sparse", "colbert"):
        layer = getattr(restored.model, f"{name}_linear")
        if name == saved:
            torch.testing.assert_close(layer.state_dict(), state, atol=0, rtol=0)
        else:
            assert layer is None
    assert restored.encode(["chair"])["dense_vecs"].shape == (1, 8)


def test_low_level_encode_requires_both_projections(checkpoint):
    save_projection(checkpoint, "sparse")
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu"], use_fp16=False)
    inputs = model.tokenizer(["chair"], return_tensors="pt")
    with pytest.raises(ValueError, match="colbert_linear.pt"):
        model.model.encode(inputs)


@pytest.mark.parametrize("saved", ["sparse", "colbert"])
def test_training_preserves_saved_projection_and_dtype(checkpoint, saved):
    state = save_projection(checkpoint, saved)
    parts = EncoderOnlyEmbedderM3Runner.get_model(str(checkpoint), torch_dtype=torch.float16)
    assert next(parts["model"].parameters()).dtype == torch.float16
    for name in ("sparse", "colbert"):
        layer = parts[f"{name}_linear"]
        assert layer.weight.dtype == torch.float16
        if name == saved:
            torch.testing.assert_close(layer.state_dict(), {k: v.half() for k, v in state.items()})


def test_dense_only_checkpoint_can_encode_and_start_training(checkpoint):
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu"], use_fp16=False)
    assert model.encode(["chair"])["dense_vecs"].shape == (1, 8)
    parts = EncoderOnlyEmbedderM3Runner.get_model(str(checkpoint))
    assert parts["sparse_linear"].weight.shape == (1, 8)
    assert parts["colbert_linear"].weight.shape == (8, 8)


def test_complete_checkpoint_can_score(checkpoint):
    save_projection(checkpoint, "sparse")
    save_projection(checkpoint, "colbert")
    model = BGEM3FlagModel(str(checkpoint), devices=["cpu"], use_fp16=False)
    scores = model.compute_score([("chair", "chair")])
    assert scores["sparse"] == [1.0]
    assert scores["colbert"] == pytest.approx([1.0])
