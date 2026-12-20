import json
import os

from FlagEmbedding.abc.evaluation.evaluator import AbsEvaluator
from FlagEmbedding.abc.evaluation.utils import evaluate_mrr


def test_evaluate_mrr_skips_unjudged_queries():
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
    results = {
        "q1": {"d1": 0.9, "d2": 0.1},
        "q2": {"d1": 0.8, "d2": 0.5},
        "q_unjudged": {"d3": 1.0},
    }

    scores = evaluate_mrr(qrels=qrels, results=results, k_values=[1, 10])

    assert scores["MRR@1"] == 0.5
    assert scores["MRR@10"] == 0.75


def test_evaluate_mrr_empty_qrels_returns_zeros():
    scores = evaluate_mrr(qrels={}, results={"q1": {"d1": 1.0}}, k_values=[1, 10])

    assert scores == {"MRR@1": 0.0, "MRR@10": 0.0}


def test_output_eval_results_to_markdown_handles_all_na_columns(tmp_path):
    eval_results = {
        "model_a": {"NoReranker": {"dev": {"ndcg_at_10": 0.5}, "test": {}}},
        "model_b": {"NoReranker": {"dev": {"ndcg_at_10": 0.6}, "test": {}}},
    }
    output_path = tmp_path / "results.md"

    AbsEvaluator.output_eval_results_to_markdown(eval_results, str(output_path), "ndcg_at_10")

    content = output_path.read_text(encoding="utf-8")
    assert "## ndcg_at_10" in content
    assert "**60.000**" in content
    assert "50.000" in content
    assert "| - |" in content
    assert "nan" not in content.lower()


def test_output_eval_results_to_markdown_handles_disjoint_splits_all_na_average(tmp_path):
    eval_results = {
        "model_a": {"NoReranker": {"dev": {"ndcg_at_10": 0.5}}},
        "model_b": {"NoReranker": {"test": {"ndcg_at_10": 0.6}}},
    }
    output_path = tmp_path / "disjoint.md"

    AbsEvaluator.output_eval_results_to_markdown(eval_results, str(output_path), ["ndcg_at_10"])

    content = output_path.read_text(encoding="utf-8")
    assert "**50.000**" in content
    assert "**60.000**" in content
    assert "nan" not in content.lower()


def test_evaluator_output_helpers_accept_bare_filenames(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    AbsEvaluator.save_search_results(
        eval_name="beir",
        model_name="bge",
        reranker_name="NoReranker",
        search_results={"q1": {"d1": 1.0}},
        output_path="search.json",
        split="test",
    )
    AbsEvaluator.output_eval_results_to_json({"test": {"ndcg_at_10": 0.5}}, "eval.json")
    AbsEvaluator.output_eval_results_to_markdown(
        {"bge": {"NoReranker": {"test": {"ndcg_at_10": 0.5}}}},
        "eval.md",
        "ndcg_at_10",
    )

    assert os.path.isfile(tmp_path / "search.json")
    assert json.loads((tmp_path / "eval.json").read_text(encoding="utf-8")) == {
        "test": {"ndcg_at_10": 0.5}
    }
    assert "**50.000**" in (tmp_path / "eval.md").read_text(encoding="utf-8")
