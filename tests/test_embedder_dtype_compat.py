import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModel, BertConfig, LlamaConfig, PreTrainedTokenizerFast

from FlagEmbedding import FlagLLMModel, FlagModel


@pytest.mark.parametrize("embedder, config", [(FlagModel, BertConfig), (FlagLLMModel, LlamaConfig)])
def test_embedder_loads_requested_dtype(tmp_path, embedder, config):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path)
    model = AutoModel.from_config(
        config(vocab_size=8, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
    )
    model.save_pretrained(tmp_path)

    encoder = embedder(str(tmp_path), devices="cpu", use_fp16=True)

    assert next(encoder.model.parameters()).dtype == torch.float16
