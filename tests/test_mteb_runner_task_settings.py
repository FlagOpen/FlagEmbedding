"""
Per-task settings of the MTEB evaluation runner.

``--examples_path`` must give each task its own few-shot examples, and a task without
examples or without a predefined instruction must not reuse the previous task's ones.

MTEB itself is replaced by a stub that records what the embedder looks like while a task
is evaluated, so no model or dataset is needed.
"""
import json
import sys
import types
from types import SimpleNamespace

import numpy as np

try:
    import mteb  # noqa: F401
except ImportError:  # the runner only needs the module to exist at import time
    sys.modules["mteb"] = types.ModuleType("mteb")

from FlagEmbedding.evaluation.mteb import runner as mteb_runner
from FlagEmbedding.evaluation.mteb.prompts import get_task_def_by_task_name_and_type
from FlagEmbedding.evaluation.mteb.runner import MTEBEvalRunner
from FlagEmbedding.evaluation.mteb.searcher import MTEBEvalDenseRetriever


class NoExamplesEmbedder:
    """Minimal stand-in for an embedder without in-context examples (e.g. the encoder-only ones)."""

    def __init__(self, instruction=None):
        self.query_instruction_for_retrieval = instruction
        self.normalize_embeddings = True
        self.model = SimpleNamespace(config=SimpleNamespace(_name_or_path="fake-model"))
        self.examples = None
        self.seen = {}

    def stop_self_pool(self):
        pass

    def encode_queries(self, queries, **kwargs):
        return np.zeros((len(queries), 4), dtype=np.float32)


class RecordingEmbedder(NoExamplesEmbedder):
    """Minimal stand-in for an in-context-learning embedder."""

    def set_examples(self, examples_for_task=None):
        self.examples = examples_for_task

    def stop_self_query_pool(self):
        pass


def _task(name, task_type="Retrieval"):
    return SimpleNamespace(metadata=SimpleNamespace(name=name, type=task_type))


def _run(monkeypatch, tmp_path, embedder, tasks, examples_path=None, use_special_instructions=False):
    class FakeMTEB:
        def __init__(self, tasks):
            self.task = tasks[0]

        def run(self, retriever, output_folder=None):
            retriever.encode_queries(["a query"])
            embedder.seen[self.task.metadata.name] = {
                "examples": embedder.examples,
                "instruction": embedder.query_instruction_for_retrieval,
            }

    fake_mteb = SimpleNamespace(get_tasks=lambda **kwargs: tasks, MTEB=FakeMTEB)
    monkeypatch.setattr(mteb_runner, "mteb", fake_mteb)

    runner = object.__new__(MTEBEvalRunner)
    runner.eval_args = SimpleNamespace(
        task_types=None, tasks=None, languages=None,
        output_dir=str(tmp_path / "out"),
        eval_output_path=str(tmp_path / "out" / "results.json"),
        use_special_instructions=use_special_instructions,
        examples_path=examples_path,
    )
    runner.retriever = MTEBEvalDenseRetriever(embedder)
    runner.read_results = lambda *args, **kwargs: {}
    runner.output_json = lambda *args, **kwargs: None
    runner.run()
    return embedder.seen


def test_examples_path_is_applied_per_task(monkeypatch, tmp_path):
    examples = [{"instruct": "Retrieve passages.", "query": "q", "response": "r"}]
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    (examples_dir / "TaskWithExamples.json").write_text(json.dumps(examples))

    seen = _run(
        monkeypatch, tmp_path, RecordingEmbedder(),
        [_task("TaskWithExamples"), _task("TaskWithoutExamples")],
        examples_path=str(examples_dir),
    )

    assert seen["TaskWithExamples"]["examples"] == examples
    assert seen["TaskWithoutExamples"]["examples"] is None


def test_examples_path_with_embedder_without_examples(monkeypatch, tmp_path):
    examples_dir = tmp_path / "examples"
    examples_dir.mkdir()
    (examples_dir / "TaskWithExamples.json").write_text(json.dumps([{"query": "q", "response": "r"}]))

    seen = _run(
        monkeypatch, tmp_path, NoExamplesEmbedder(),
        [_task("TaskWithExamples")],
        examples_path=str(examples_dir),
    )

    assert "TaskWithExamples" in seen


def test_task_without_instruction_does_not_reuse_previous_instruction(monkeypatch, tmp_path):
    seen = _run(
        monkeypatch, tmp_path, RecordingEmbedder(instruction="default instruction"),
        [_task("ArguAna"), _task("SomeCustomTaskWithoutInstruction")],
        use_special_instructions=True,
    )

    assert seen["ArguAna"]["instruction"] == get_task_def_by_task_name_and_type("ArguAna", "Retrieval")
    assert seen["SomeCustomTaskWithoutInstruction"]["instruction"] == "default instruction"
