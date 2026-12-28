"""
Test basic functionality of BGE embedder models with Transformers v5.

This test loads a small/public BGE checkpoint and runs a single encode on toy strings,
verifying that the shape/dtype are correct and that cosine similarity is sane.
"""
import os
import weakref

import pytest
import torch
import numpy as np
from FlagEmbedding import FlagModel

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def test_bge_embedder_basic(device):
    """Test basic functionality of BGE embedder."""
    # Load a small BGE model
    model_name = "BAAI/bge-base-en-v1.5"
    model = FlagModel(model_name, device=device)
    
    # Test encoding single strings
    query = "What is the capital of France?"
    passage = "Paris is the capital and most populous city of France."
    
    # Get embeddings
    query_embedding = model.encode(query)
    passage_embedding = model.encode(passage)
    
    # Check shapes and types
    assert isinstance(query_embedding, np.ndarray)
    assert isinstance(passage_embedding, np.ndarray)
    assert query_embedding.ndim == 1  # Should be a 1D vector
    assert passage_embedding.ndim == 1  # Should be a 1D vector
    
    # Check that embeddings have reasonable values
    assert not np.isnan(query_embedding).any()
    assert not np.isnan(passage_embedding).any()
    
    # Check cosine similarity is reasonable (should be high for related texts)
    similarity = cosine_similarity(query_embedding, passage_embedding)
    assert 0 <= similarity <= 1  # Cosine similarity range
    assert similarity > 0.5  # These texts should be somewhat similar

def test_bge_embedder_batch(device):
    """Test batch encoding with BGE embedder."""
    # Load a small BGE model
    model_name = "BAAI/bge-base-en-v1.5"
    model = FlagModel(model_name, device=device)
    
    # Test batch encoding
    queries = [
        "What is the capital of France?",
        "Who wrote Romeo and Juliet?"
    ]
    
    # Get embeddings
    embeddings = model.encode(queries)
    
    # Check shapes and types
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.ndim == 2  # Should be a 2D array (batch_size x embedding_dim)
    assert embeddings.shape[0] == len(queries)
    
    # Check that embeddings have reasonable values
    assert not np.isnan(embeddings).any()


@pytest.mark.parametrize("convert_to_numpy", [False, True])
def test_unnormalized_cls_releases_previous_batches(convert_to_numpy):
    model = FlagModel(
        os.environ.get("FLAGEMBEDDING_ENCODER_MODEL", "BAAI/bge-base-en-v1.5"),
        devices="cpu", use_fp16=False, normalize_embeddings=False,
    )
    live_storages = weakref.WeakSet()
    counts = []

    def track_hidden_states(module, args, output):
        live_storages.add(output.last_hidden_state.untyped_storage())
        counts.append(len(live_storages))

    with model.model.register_forward_hook(track_hidden_states):
        model.encode(["one", "two", "three", "four"], batch_size=1, convert_to_numpy=convert_to_numpy)

    # During a forward pass the previous batch can still be in scope.
    assert max(counts) <= 2
