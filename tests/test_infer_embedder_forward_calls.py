"""
Check that the embedders run the model once per batch.

Before encoding, each embedder runs the model on its first batch to find a batch size that
fits in memory. These tests check that this output is reused for the first batch, so no batch
goes through the model twice, and that the embeddings are the same as before.

The tests build tiny random models in a temporary folder, so they need no downloads and run in
a few seconds on CPU.
"""
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast, LlamaConfig, LlamaModel

from FlagEmbedding import (
    BGEM3FlagModel,
    FlagICLModel,
    FlagLLMModel,
    FlagModel,
    FlagPseudoMoEModel,
)

# Five sentences of different lengths: with batch_size=2 they make batches of 2, 2 and 1.
SENTENCES = [
    "what is the capital of france?",
    "paris",
    "a much longer sentence about how rerankers and embedders turn text into vectors",
    "short one",
    "the batch size check should not cost a second forward pass",
]
BATCH_SIZE = 2
EXPECTED_BATCH_SIZES = [2, 2, 1]


def _write_tokenizer(path):
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "?", ".", ",", "<", ">", "\n", ":"]
    vocab += list(letters) + ["##" + c for c in letters]
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(path)
    return tokenizer


@pytest.fixture(scope="module")
def encoder_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_encoder")
    tokenizer = _write_tokenizer(path)
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
    BertModel(config).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def decoder_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_decoder")
    tokenizer = _write_tokenizer(path)
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, intermediate_size=64,
                         max_position_embeddings=1024, pad_token_id=tokenizer.pad_token_id)
    LlamaModel(config).save_pretrained(path)
    return str(path)


def _forward_batch_sizes(forward_mock):
    """Batch size of every model forward call (BGE-M3's wrapper takes the inputs positionally)."""
    sizes = []
    for call in forward_mock.call_args_list:
        inputs = call.kwargs if "input_ids" in call.kwargs else call.args[0]
        sizes.append(int(inputs["input_ids"].shape[0]))
    return sizes


def _dense(output):
    return output["dense_vecs"] if isinstance(output, dict) else output


# name -> (how to build the embedder, which encode method to call)
EMBEDDERS = {
    "FlagModel": (lambda enc, dec, device: FlagModel(enc, use_fp16=False, devices=device), "encode"),
    "BGEM3FlagModel": (lambda enc, dec, device: BGEM3FlagModel(enc, use_fp16=False, devices=device), "encode"),
    "FlagLLMModel": (lambda enc, dec, device: FlagLLMModel(dec, use_fp16=False, devices=device), "encode"),
    "FlagICLModel-queries": (lambda enc, dec, device: FlagICLModel(dec, use_fp16=False, devices=device),
                             "encode_queries"),
    "FlagICLModel-corpus": (lambda enc, dec, device: FlagICLModel(dec, use_fp16=False, devices=device),
                            "encode_corpus"),
    "FlagPseudoMoEModel": (lambda enc, dec, device: FlagPseudoMoEModel(
        dec, use_fp16=False, use_bf16=False, trust_remote_code=False, devices=device), "encode"),
}


@pytest.fixture(params=list(EMBEDDERS), scope="module")
def embedder(request, encoder_path, decoder_path, device):
    build, method = EMBEDDERS[request.param]
    model = build(encoder_path, decoder_path, device)
    return model, getattr(model, method)


def test_each_batch_runs_the_model_once(embedder):
    model, encode = embedder
    with patch.object(model.model, "forward", wraps=model.model.forward) as forward:
        encode(SENTENCES, batch_size=BATCH_SIZE)
    assert _forward_batch_sizes(forward) == EXPECTED_BATCH_SIZES


def test_single_sentence_runs_the_model_once(embedder):
    model, encode = embedder
    with patch.object(model.model, "forward", wraps=model.model.forward) as forward:
        encode(SENTENCES[0])
    assert _forward_batch_sizes(forward) == [1]


def test_batched_embeddings_match_one_at_a_time(embedder):
    model, encode = embedder
    batched = _dense(encode(SENTENCES, batch_size=BATCH_SIZE))
    one_at_a_time = np.stack([_dense(encode(sentence)) for sentence in SENTENCES])
    assert batched.shape == one_at_a_time.shape
    np.testing.assert_allclose(batched, one_at_a_time, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("sentences", [SENTENCES[0], SENTENCES])
def test_m3_first_batch_keeps_truncate_dim(encoder_path, device, sentences):
    model = BGEM3FlagModel(encoder_path, use_fp16=False, devices=device, truncate_dim=8)
    dense = model.encode(sentences, batch_size=BATCH_SIZE)["dense_vecs"]
    assert dense.shape[-1] == 8
