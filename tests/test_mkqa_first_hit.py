import importlib.util
from pathlib import Path
from unittest.mock import patch


# Load the metric without importing the model and GPU dependencies.
path = Path(__file__).resolve().parents[1] / "FlagEmbedding/evaluation/mkqa/utils/compute_metrics.py"
spec = importlib.util.spec_from_file_location("mkqa_metrics", path)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


def test_recall_stops_at_first_matching_passage():
    contexts = [["Café", "later", "café"], [None, "no", "YES"], ["no", "no", "no"]]
    answers = [["cafe\u0301"], ["yes"], ["absent"]]
    with patch.object(metrics, "has_answer", wraps=metrics.has_answer) as match:
        scores = metrics.evaluate_qa_recall(contexts, answers, [1, 2, 3])
    assert scores == [1 / 3, 1 / 3, 2 / 3]
    assert match.call_count == 6  # one early hit, two checks after None, three misses


def test_check_answer_still_returns_all_hits():
    example = {"answers": ["yes"], "ctxs": ["yes", None, "no", "YES"]}
    assert metrics.check_answer(example, metrics.SimpleTokenizer()) == [True, False, False, True]
