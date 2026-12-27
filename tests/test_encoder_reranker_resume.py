"""Offline checkpoint round trip for the encoder-only reranker."""

import json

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


@pytest.mark.parametrize("key", ["classifier.weight", "bert.embeddings.LayerNorm.bias"])
def test_resume_checks_shard_contents_not_just_index(trainer, tmp_path, key):
    classifier = trainer.model.model
    classifier.save_pretrained(tmp_path, max_shard_size="1KB")
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    shard = tmp_path / index["weight_map"][key]
    contents = {name: tensor.clone() for name, tensor in load_file(shard).items()}
    expected = contents.pop(key)
    save_file(contents, shard, metadata={"format": "pt"})
    with torch.no_grad():
        classifier.state_dict()[key].fill_(87)

    hooks = tuple(classifier._load_state_dict_pre_hooks)
    with pytest.raises(RuntimeError, match=key):
        trainer._load_from_checkpoint(str(tmp_path))

    # A failed load must not leak hooks or per-checkpoint state into the retry.
    assert tuple(classifier._load_state_dict_pre_hooks) == hooks
    contents[key] = expected
    save_file(contents, shard, metadata={"format": "pt"})
    trainer._load_from_checkpoint(str(tmp_path))
    torch.testing.assert_close(classifier.state_dict()[key], expected, atol=0, rtol=0)


@pytest.mark.parametrize("sharded", [False, True])
def test_resume_rejects_conflicting_layer_norm_names(trainer, tmp_path, sharded):
    weights = trainer.model.model.state_dict()
    key = "bert.embeddings.LayerNorm.weight"
    legacy = {"bert.embeddings.LayerNorm.gamma": torch.full_like(weights[key], 6)}
    if sharded:
        index = {}
        for filename, shard in (("native.safetensors", weights), ("legacy.safetensors", legacy)):
            save_file(shard, tmp_path / filename, metadata={"format": "pt"})
            index.update({name: filename for name in shard})
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    else:
        save_file({**weights, **legacy}, tmp_path / "model.safetensors", metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match=key):
        trainer._load_from_checkpoint(str(tmp_path))


def test_resume_allows_tied_and_ignored_keys(trainer, tmp_path):
    classifier = trainer.model.model
    trainer.save_model()
    classifier.register_parameter("tied_weight", classifier.classifier.weight)
    classifier.register_buffer("derived_buffer", torch.zeros(1))
    classifier.register_buffer("optional_buffer", torch.zeros(1))
    classifier._keys_to_ignore_on_save = ["derived_buffer"]
    classifier._keys_to_ignore_on_load_missing = [r"^optional_"]
    expected = classifier.classifier.weight.detach().clone()
    with torch.no_grad():
        classifier.classifier.weight.zero_()
    trainer._load_from_checkpoint(str(tmp_path))
    torch.testing.assert_close(classifier.tied_weight, expected, atol=0, rtol=0)


@pytest.mark.skipif("save_safetensors" not in TrainingArguments.__dataclass_fields__, reason="Transformers 4.x only")
@pytest.mark.parametrize("existing_safetensors", [False, True])
def test_resume_with_save_safetensors_disabled(trainer, tmp_path, existing_safetensors):
    if existing_safetensors:
        # Older encoder trainers always saved safetensors, regardless of this flag.
        trainer.save_model()
        assert (tmp_path / "model.safetensors").is_file()
    trainer.args.save_safetensors = False
    if not existing_safetensors:
        trainer.save_model()
        assert (tmp_path / "pytorch_model.bin").is_file()

    weight = trainer.model.model.classifier.weight
    expected = weight.detach().clone()
    with torch.no_grad():
        weight.zero_()
    trainer._load_from_checkpoint(str(tmp_path))
    assert trainer.args.save_safetensors is False
    torch.testing.assert_close(weight, expected, atol=0, rtol=0)
