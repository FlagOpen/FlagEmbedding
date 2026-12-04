"""The query instruction of the same-dataset batches matches the per-sample training dataset."""

import json

import pytest

from FlagEmbedding.abc.finetune.embedder import (
    AbsEmbedderDataArguments,
    AbsEmbedderSameDatasetTrainDataset,
    AbsEmbedderTrainDataset,
)


def _write_jsonl(path, with_prompt):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(4):
            sample = {"query": f"query {i}", "pos": [f"pos {i}"], "neg": [f"neg {i}", f"other {i}"]}
            if with_prompt:
                sample["prompt"] = "Data prompt: "
            f.write(json.dumps(sample) + "\n")
    return str(path)


def _queries(train_data, same_dataset_within_batch, **instruction_args):
    args = AbsEmbedderDataArguments(
        train_data=[train_data],
        train_group_size=2,
        same_dataset_within_batch=same_dataset_within_batch,
        small_threshold=0,
        drop_threshold=0,
        **instruction_args,
    )
    if same_dataset_within_batch:
        dataset = AbsEmbedderSameDatasetTrainDataset(
            args=args, default_batch_size=4, seed=0, tokenizer=None
        )
        return sorted(dataset[0][0])
    dataset = AbsEmbedderTrainDataset(args=args, tokenizer=None)
    return sorted(dataset[i][0] for i in range(len(dataset)))


@pytest.mark.parametrize("with_prompt", [False, True])
@pytest.mark.parametrize(
    "instruction_args",
    [{}, {"query_instruction_for_retrieval": "Instruction: "}],
)
def test_same_dataset_query_instruction_matches_per_sample_dataset(
    tmp_path, with_prompt, instruction_args
):
    train_data = _write_jsonl(tmp_path / "train.jsonl", with_prompt)

    same_dataset = _queries(train_data, True, **instruction_args)

    assert same_dataset == _queries(train_data, False, **instruction_args)
    if not instruction_args:
        # no instruction requested: queries are used as they are, never prefixed with "None"
        assert same_dataset == [f"query {i}" for i in range(4)]
