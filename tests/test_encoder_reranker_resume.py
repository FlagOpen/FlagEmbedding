"""Offline checkpoint round trip for the encoder-only reranker."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    PreTrainedTokenizerFast,
    TrainingArguments,
)

from FlagEmbedding.finetune.reranker.encoder_only.base import (
    CrossEncoderModel,
    EncoderOnlyRerankerTrainer,
)


@pytest.fixture
def trainer(tmp_path):
    vocab = {"[PAD]": 0, "[UNK]": 1, "Yes": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    config = BertConfig(
        vocab_size=8,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_labels=1,
    )
    return EncoderOnlyRerankerTrainer(
        model=CrossEncoderModel(BertForSequenceClassification(config), tokenizer=tokenizer),
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        processing_class=tokenizer,
    )


@pytest.mark.parametrize("layout", ["native", "legacy", "legacy_sharded"])
def test_resume_restores_saved_reranker_weights(trainer, tmp_path, layout):
    with torch.no_grad():
        trainer.model.model.bert.embeddings.LayerNorm.bias.fill_(0.25)
    if layout == "native":
        trainer.save_model()
    else:
        # Some Transformers versions save legacy keys after from_pretrained().
        legacy = {}
        for key, tensor in trainer.model.model.state_dict().items():
            name = key.replace("LayerNorm.weight", "LayerNorm.gamma")
            name = name.replace("LayerNorm.bias", "LayerNorm.beta")
            legacy[name] = tensor
        sharded = layout == "legacy_sharded"
        trainer.model.model.save_pretrained(
            tmp_path, state_dict=legacy, max_shard_size="1KB" if sharded else "1MB"
        )
        if sharded:
            index = tmp_path / "model.safetensors.index.json"
            assert "bert.embeddings.LayerNorm.beta" in index.read_text()
            assert not (tmp_path / "model.safetensors").exists()
    expected = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    with torch.no_grad():
        for param in trainer.model.parameters():
            param.zero_()

    trainer._load_from_checkpoint(trainer.args.output_dir)

    for key, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_resume_respects_explicit_model(trainer):
    trainer.save_model()
    target = BertForSequenceClassification(trainer.model.config)
    with torch.no_grad():
        target.classifier.weight.zero_()

    trainer._load_from_checkpoint(trainer.args.output_dir, model=target)

    assert torch.equal(target.classifier.weight, trainer.model.model.classifier.weight)


def test_resume_reports_missing_classifier_weight(trainer, tmp_path):
    weights = trainer.model.model.state_dict()
    del weights["classifier.weight"]
    trainer.model.model.save_pretrained(tmp_path, state_dict=weights)

    with pytest.raises(RuntimeError, match="classifier.weight"):
        trainer._load_from_checkpoint(str(tmp_path))
