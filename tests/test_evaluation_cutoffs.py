from FlagEmbedding.abc.evaluation import AbsEvaluator


def test_repeated_cutoffs_do_not_change_retrieval_metrics():
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
    results = {"q1": {"d1": 1.0}, "q2": {"d1": 1.0, "d2": 0.5}}
    cutoffs = [1, 3, 1]

    expected = AbsEvaluator.compute_metrics(qrels, results, [1, 3])
    scores = AbsEvaluator.compute_metrics(qrels, results, cutoffs)

    assert scores == expected
    assert scores["mrr_at_1"] == 0.5
    assert scores["mrr_at_3"] == 0.75
    assert cutoffs == [1, 3, 1]
