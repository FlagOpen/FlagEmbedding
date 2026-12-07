"""
Multi-device query encoding of ICLLLMEmbedder.

Queries are encoded by a dedicated worker pool (``query_pool``). The workers get a pickled
copy of the embedder when the pool starts, so later changes to the instruction or the
few-shot examples must still reach them, and ``stop_self_pool()`` (what the evaluation
runners call between datasets and before reranking) must stop that pool too.

Runs on two CPU "devices" with a tiny randomly initialised Llama model built offline.
"""
import os

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast

from FlagEmbedding.inference.embedder.decoder_only.icl import ICLLLMEmbedder

QUERIES = ["what is a cat", "how do planes fly", "who wrote hamlet"]


@pytest.fixture(scope="module")
def tiny_llama_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_llama")
    words = ["[PAD]", "[UNK]", "<s>", "</s>"] + sorted(set(
        "what is a cat how do planes fly who wrote hamlet task a b c d e retrieve "
        "the answer query response instruct < > \n : example".split(" ")
    ))
    vocab = {w: i for i, w in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", bos_token="<s>", eos_token="</s>"
    )
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, pad_token_id=vocab["[PAD]"],
    )
    LlamaModel(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def _is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _embedder(path, devices, instruction):
    return ICLLLMEmbedder(path, use_fp16=False, devices=devices, query_instruction_for_retrieval=instruction)


def test_query_pool_follows_instruction_and_examples_changes(tiny_llama_dir):
    model = _embedder(tiny_llama_dir, ["cpu", "cpu"], "task a")
    try:
        first = model.encode_queries(QUERIES)

        # what the BEIR / BRIGHT / MTEB runners do between datasets, without re-encoding the corpus
        model.query_instruction_for_retrieval = "task b c d"
        model.set_examples([{"instruct": "task e", "query": "what is a cat", "response": "the answer"}])
        second = model.encode_queries(QUERIES)
    finally:
        model.stop_self_pool()

    reference = _embedder(tiny_llama_dir, ["cpu"], "task b c d")
    reference.set_examples([{"instruct": "task e", "query": "what is a cat", "response": "the answer"}])
    expected = reference.encode_queries(QUERIES)

    assert not np.allclose(first, second)
    np.testing.assert_allclose(second, expected, atol=1e-5)


def test_stop_self_pool_stops_query_pool(tiny_llama_dir):
    model = _embedder(tiny_llama_dir, ["cpu", "cpu"], "task a")
    try:
        model.encode_queries(QUERIES)
        pids = [p.pid for p in model.query_pool["processes"]]
        assert all(_is_running(pid) for pid in pids)

        model.stop_self_pool()

        assert model.query_pool is None
        assert not any(_is_running(pid) for pid in pids)
    finally:
        model.stop_self_pool()
