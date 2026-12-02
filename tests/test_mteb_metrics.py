import json
import sys
from pathlib import Path
from runpy import run_path
from types import ModuleType

import pytest


@pytest.fixture
def output_json(monkeypatch):
    # Load the report writer without its optional benchmark and model dependencies.
    imports = {
        "mteb": {},
        "pandas": {},
        "FlagEmbedding.abc.evaluation": {"AbsEvalRunner": object, "AbsEvalModelArgs": object},
        "_mteb_test.arguments": {"MTEBEvalArgs": object},
        "_mteb_test.searcher": {"MTEBEvalDenseRetriever": object, "MTEBEvalReranker": object},
        "_mteb_test.prompts": {"get_task_def_by_task_name_and_type": None},
    }
    for name, attributes in imports.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).resolve().parents[1] / "FlagEmbedding/evaluation/mteb/runner.py"
    return run_path(str(path), run_name="_mteb_test.runner")["MTEBEvalRunner"].output_json


@pytest.mark.parametrize("retrieval_first", [True, False])
def test_cqadupstack_counts_only_in_its_task_type(output_json, tmp_path, retrieval_first):
    retrieval = {
        "CQADupstackAndroidRetrieval": 40,
        "CQADupstackEnglishRetrieval": 60,
        "OtherRetrieval": 90,
    }
    classification = {"ClassificationTask": 80}
    items = [("Retrieval", retrieval), ("Classification", classification)]
    results = dict(items if retrieval_first else reversed(items))
    summary_path = tmp_path / "summary.json"

    output_json(None, results, str(summary_path))

    assert json.loads(summary_path.read_text(encoding="utf-8")) == {
        "Retrieval": {"CQADupstack": 50, "OtherRetrieval": 90, "Avg": 70},
        "Classification": {"ClassificationTask": 80, "Avg": 80},
        "Avg": 73.33,
    }
