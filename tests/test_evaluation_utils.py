import unittest

from FlagEmbedding.abc.evaluation.utils import evaluate_recall_cap


class EvaluateRecallCapTests(unittest.TestCase):
    def test_negative_only_query_contributes_zero_to_average(self):
        qrels = {"positive": {"a": 1}, "negative_only": {"b": 0}}
        results = {"positive": {"a": 0.9}, "negative_only": {"b": 0.8}}

        self.assertEqual(
            evaluate_recall_cap(qrels, results, [1, 10]),
            {"R_cap@1": 0.5, "R_cap@10": 0.5},
        )

    def test_empty_judgments_contribute_zero(self):
        qrels = {"empty": {}}
        results = {"empty": {"a": 0.9}}

        self.assertEqual(
            evaluate_recall_cap(qrels, results, [1, 10]),
            {"R_cap@1": 0.0, "R_cap@10": 0.0},
        )
