"""
Regression tests for MKQA QA recall computation.

A blank (empty or whitespace-only) answer alias tokenizes to an empty
list, which used to match a zero-length slice of any passage and turn a
retrieval miss into a hit (see issue #1660).
"""

import importlib.util
from pathlib import Path

import pytest

# Load compute_metrics directly instead of importing the FlagEmbedding
# package, whose __init__ pulls in the inference stack (torch etc.).
# The metric helpers only depend on `regex`, so keep this test light.
_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "FlagEmbedding"
    / "evaluation"
    / "mkqa"
    / "utils"
    / "compute_metrics.py"
)
_spec = importlib.util.spec_from_file_location("mkqa_compute_metrics", _MODULE_PATH)
_compute_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_compute_metrics)

evaluate_qa_recall = _compute_metrics.evaluate_qa_recall
has_answer = _compute_metrics.has_answer
SimpleTokenizer = _compute_metrics.SimpleTokenizer


@pytest.mark.parametrize("blank_alias", ["", "   "])
def test_blank_alias_does_not_match_unrelated_passage(blank_alias):
    tokenizer = SimpleTokenizer()
    assert has_answer(["Berlin", blank_alias], "unrelated data", tokenizer) is False
    assert has_answer([blank_alias], "unrelated data", tokenizer) is False


@pytest.mark.parametrize("blank_alias", ["", "   "])
def test_blank_alias_does_not_inflate_recall(blank_alias):
    ctxs = [["unrelated data"]]
    assert evaluate_qa_recall(ctxs, [["Berlin", blank_alias]], k_values=[1]) == [0.0]


def test_nonblank_alias_still_matches():
    tokenizer = SimpleTokenizer()
    assert has_answer(["Berlin", ""], "Berlin is a city", tokenizer) is True
    ctxs = [["Berlin is a city"]]
    assert evaluate_qa_recall(ctxs, [["Berlin", "   "]], k_values=[1]) == [1.0]
