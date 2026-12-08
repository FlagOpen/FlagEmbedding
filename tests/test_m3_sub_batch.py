"""Regression tests for M3 unified fine-tuning with ``sub_batch_size``."""

import torch
from transformers import BertConfig, BertModel, BertTokenizer

from FlagEmbedding.abc.finetune.embedder.AbsDataset import AbsEmbedderCollator
from FlagEmbedding.finetune.embedder.encoder_only.m3.modeling import EncoderOnlyEmbedderM3Model
from FlagEmbedding.finetune.embedder.encoder_only.m3.runner import EncoderOnlyEmbedderM3Runner


WORDS = (
    "the a of to and in is it what how capital france paris city river long "
    "short query passage document text about very really model"
).split()


def _build_tiny_model(path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizer(str(path / "vocab.txt"), eos_token="[SEP]")
    tokenizer.save_pretrained(str(path))
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=128,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    torch.manual_seed(0)
    BertModel(config).save_pretrained(str(path))
    return tokenizer


FEATURES = [
    ("what is the capital of france", ["paris is the capital of france", "the river is long"], None),
    ("how", ["a city", "the model is a very very really long text about the document and the passage"], None),
]


def _loss(path, tokenizer, sub_batch_size):
    torch.manual_seed(0)
    model = EncoderOnlyEmbedderM3Model(
        EncoderOnlyEmbedderM3Runner.get_model(str(path)),
        tokenizer=tokenizer,
        sub_batch_size=sub_batch_size,
        unified_finetuning=True,
    )
    model.train()
    collator = AbsEmbedderCollator(
        tokenizer=tokenizer, query_max_len=32, passage_max_len=64,
        sub_batch_size=sub_batch_size, padding=True, return_tensors="pt",
    )
    batch = collator(FEATURES)
    if sub_batch_size > 0:
        # sub-batches are padded independently, so their lengths differ
        assert len({b["input_ids"].shape[1] for b in batch["passages"]}) > 1
    return model(**batch).loss


def test_m3_unified_finetuning_with_sub_batch_size(tmp_path):
    tokenizer = _build_tiny_model(tmp_path)

    full_batch_loss = _loss(tmp_path, tokenizer, sub_batch_size=-1)
    sub_batch_loss = _loss(tmp_path, tokenizer, sub_batch_size=1)

    assert torch.isfinite(sub_batch_loss)
    assert torch.allclose(sub_batch_loss, full_batch_loss, atol=1e-5)


def test_pad_and_cat_colbert_vecs_respects_padding_side(tmp_path):
    tokenizer = _build_tiny_model(tmp_path)
    model = EncoderOnlyEmbedderM3Model(
        EncoderOnlyEmbedderM3Runner.get_model(str(tmp_path)), tokenizer=tokenizer,
    )
    a = torch.ones(1, 2, 3)
    b = torch.full((2, 4, 3), 2.0)

    tokenizer.padding_side = "right"
    out = model._pad_and_cat_colbert_vecs([a, b])
    assert out.shape == (3, 4, 3)
    assert torch.equal(out[0, :2], a[0]) and torch.equal(out[0, 2:], torch.zeros(2, 3))

    tokenizer.padding_side = "left"
    out = model._pad_and_cat_colbert_vecs([a, b])
    assert torch.equal(out[0, 2:], a[0]) and torch.equal(out[0, :2], torch.zeros(2, 3))
    assert torch.equal(out[1:], b)
