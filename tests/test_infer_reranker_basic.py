"""
Test basic functionality of reranker models with Transformers v5.

This test instantiates a lightweight reranker and calls compute_score on query/doc pairs
to validate the forward pass.
"""

from unittest.mock import patch

import pytest
import torch
import numpy as np
from FlagEmbedding import FlagReranker


def test_reranker_basic(device):
    """Test basic functionality of reranker."""
    # Load a lightweight reranker model
    model_name = "BAAI/bge-reranker-base"
    model = FlagReranker(model_name, devices=device)

    # Test scoring a single query-document pair
    query = "What is the capital of France?"
    passage = "Paris is the capital and most populous city of France."

    # Get score
    pair = [(query, passage)]
    with patch.object(model.model, "forward", wraps=model.model.forward) as forward:
        scores = model.compute_score(pair)
    forward.assert_called_once()
    score = scores[0]

    # Check score type and range
    assert isinstance(score, float)
    # Scores are typically in a reasonable range (model-dependent)
    assert -100 < score < 100


def test_reranker_batch(device):
    """Test batch scoring with reranker."""
    # Load a lightweight reranker model
    model_name = "BAAI/bge-reranker-base"
    model = FlagReranker(model_name, devices=device)

    # Test batch scoring
    query = "What is the capital of France?"
    passages = [
        "Paris is the capital and most populous city of France.",
        "Berlin is the capital and largest city of Germany.",
        "London is the capital and largest city of England and the United Kingdom.",
    ]

    # Create pairs for scoring
    pairs = [(query, passage) for passage in passages]

    # Get scores
    with patch.object(model.model, "forward", wraps=model.model.forward) as forward:
        scores = model.compute_score(pairs, batch_size=2)
    assert [call.kwargs["input_ids"].size(0) for call in forward.call_args_list] == [2, 1]

    # Check scores shape and type
    assert isinstance(scores, list)
    assert len(scores) == len(passages)
    assert all(isinstance(score, float) for score in scores)

    # Check that Paris (correct answer) gets highest score
    paris_score = scores[0]
    assert paris_score == max(scores), "Paris should have the highest score"
