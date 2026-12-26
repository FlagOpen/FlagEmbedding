"""Offline checkpoint round trip for the encoder-only reranker."""

import pytest
import torch
from safetensors.torch import load_file, save_file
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
        vocab_size=8, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_labels=1,
    )
    return EncoderOnlyRerankerTrainer(
        model=CrossEncoderModel(BertForSequenceClassification(config), tokenizer=tokenizer),
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        processing_class=tokenizer,
    )


@pytest.mark.parametrize("legacy_names", [False, True])
def test_resume_restores_saved_reranker_weights(trainer, tmp_path, legacy_names):
    with torch.no_grad():
        trainer.model.model.bert.embeddings.LayerNorm.bias.fill_(0.25)
    trainer.save_model()
    if legacy_names:
        # Some Transformers versions save legacy keys after from_pretrained().
        path = tmp_path / "model.safetensors"
        weights = load_file(str(path))
        weights = {
            key.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): value
            for key, value in weights.items()
        }
        save_file(weights, str(path), metadata={"format": "pt"})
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
