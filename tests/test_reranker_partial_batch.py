"""Regression tests: reranker fine-tuning must group scores by query even when the
batch holds fewer queries than ``per_device_train_batch_size`` (last batch of an epoch)."""

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from FlagEmbedding.abc.finetune.reranker.AbsDataset import AbsRerankerCollator
from FlagEmbedding.finetune.reranker.encoder_only.base.modeling import CrossEncoderModel


WORDS = "what is the capital of france paris city river long how a model text".split()


@pytest.fixture()
def tiny_reranker(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizer(str(tmp_path / "vocab.txt"))
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=64, num_labels=1,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    torch.manual_seed(0)
    base = BertForSequenceClassification(config)
    # per_device_train_batch_size=4, but the final batch only has 2 queries
    model = CrossEncoderModel(base, tokenizer=tokenizer, train_batch_size=4)
    model.train()
    return tokenizer, model


def _features(tokenizer, group_size, with_teacher=False):
    groups = [
        ("what is the capital of france", "paris is the capital", "the river"),
        ("how long", "the river is long", "a city"),
    ]
    features = []
    for query, pos, neg in groups:
        passages = [pos] + [neg] * (group_size - 1)
        encoded = [tokenizer(query, p, truncation=True) for p in passages]
        teacher = [1.0] + [0.0] * (group_size - 1) if with_teacher else None
        features.append((encoded, teacher))
    return features


def _record_loss_inputs(model):
    seen = {}
    orig = model.compute_loss

    def spy(scores, target):
        seen["scores"], seen["target"] = scores.detach(), target
        return orig(scores, target)

    model.compute_loss = spy
    return seen


def test_partial_batch_is_grouped_per_query(tiny_reranker):
    tokenizer, model = tiny_reranker
    collator = AbsRerankerCollator(tokenizer=tokenizer, padding=True, return_tensors="pt")
    batch = collator(_features(tokenizer, group_size=8))
    seen = _record_loss_inputs(model)

    out = model(**batch)

    # 2 queries x 8 passages: each row must be one query's group, positive at index 0
    assert seen["scores"].shape == (2, 8)
    assert seen["target"].tolist() == [0, 0]
    expected = torch.nn.functional.cross_entropy(out.scores.detach().view(2, 8), torch.zeros(2, dtype=torch.long))
    assert torch.allclose(out.loss.detach(), expected, atol=1e-6)


def test_partial_batch_not_divisible_by_train_batch_size(tiny_reranker):
    tokenizer, model = tiny_reranker
    collator = AbsRerankerCollator(tokenizer=tokenizer, padding=True, return_tensors="pt")
    # 2 queries x 3 passages = 6 scores, which cannot be viewed as (4, -1)
    batch = collator(_features(tokenizer, group_size=3, with_teacher=True))
    seen = _record_loss_inputs(model)

    out = model(**batch)

    assert seen["scores"].shape == (2, 3)
    assert torch.isfinite(out.loss)


def test_group_size_missing_falls_back_to_train_batch_size(tiny_reranker):
    tokenizer, model = tiny_reranker
    assert model.get_batch_size(16) == 4
    assert model.get_batch_size(16, group_size=8) == 2
    with pytest.raises(ValueError):
        model.get_batch_size(15, group_size=8)
