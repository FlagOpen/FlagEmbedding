"""MiniCPM layerwise inference RoPE compatibility across Transformers releases."""

import importlib
from copy import deepcopy

import pytest
import torch


@pytest.fixture
def minicpm():
    package = "FlagEmbedding.inference.reranker.decoder_only.models"
    config = importlib.import_module(f"{package}.configuration_minicpm_reranker")
    modeling = importlib.import_module(f"{package}.modeling_minicpm_reranker")
    return config.LayerWiseMiniCPMConfig, modeling


@pytest.mark.parametrize("options,embedding_class", [
    ({}, "MiniCPMRotaryEmbedding"),
    ({"rope_scaling": {"type": "linear", "factor": 2.0}}, "MiniCPMLinearScalingRotaryEmbedding"),
    ({"rope_scaling": {"type": "dynamic", "factor": 2.0}}, "MiniCPMDynamicNTKScalingRotaryEmbedding"),
    ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "MiniCPMLinearScalingRotaryEmbedding"),
    ({"rope_parameters": {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 12000.0}}, "MiniCPMDynamicNTKScalingRotaryEmbedding"),
])
def test_rope_initialization_and_config_roundtrip(minicpm, options, embedding_class):
    config_cls, modeling = minicpm
    original = deepcopy(options)
    config = config_cls(hidden_size=16, num_attention_heads=2,
                        num_key_value_heads=2, num_hidden_layers=1,
                        intermediate_size=32, max_position_embeddings=16,
                        **options)
    assert options == original
    expected_theta = options.get("rope_parameters", {}).get("rope_theta", 10000.0)
    for loaded_config in (config, config_cls.from_dict(config.to_dict())):
        attention = modeling.MiniCPMAttention(loaded_config, layer_idx=0)
        assert isinstance(attention.rotary_emb, getattr(modeling, embedding_class))
        assert attention.rotary_emb.base == expected_theta
        x = torch.randn(1, 4, 16)
        output = attention(x, position_ids=torch.arange(4).unsqueeze(0))[0]
        assert output.shape == x.shape
        assert torch.isfinite(output).all()


@pytest.mark.parametrize("scaling", [
    {"rope_type": "linear"},
    {"type": "linear", "rope_type": "dynamic", "factor": 2.0},
    {"rope_type": "unsupported", "factor": 2.0},
])
def test_invalid_rope_config_is_rejected(minicpm, scaling):
    config_cls, _ = minicpm
    with pytest.raises(ValueError):
        config_cls(rope_scaling=scaling)
