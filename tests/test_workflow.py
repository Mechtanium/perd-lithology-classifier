"""Tests of the operations in workflow.py."""

import asyncio
import json

import pytest
from test_lithology_classifier import as_text, synthetic_logs

import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


def typed(rows, op):
    types = workflow.workflow.ops[op].output_item_types
    return all(tuple(type(v) for v in row) == types for row in rows)


def test_the_operations_are_registered():
    assert sorted(workflow.workflow.ops) == ["classify", "example_logs", "predict_table", "train"]


def test_classify_scores_the_bundled_well_against_the_benchmark():
    rows = collect(workflow.classify())
    assert typed(rows, "classify")
    scores = {row[1]: row for row in rows if row[0] == "score"}
    assert set(scores) == {"LightGBM", "Always Shale"}
    assert scores["LightGBM"][2] == pytest.approx(-0.610, abs=0.0005)
    assert scores["LightGBM"][2] > scores["Always Shale"][2]
    assert len([row for row in rows if row[0] == "class"]) == 12
    depths = [row[2] for row in rows if row[0] == "depth"]
    assert len(depths) == 11683 and depths == sorted(depths)


def test_classify_without_labels_gives_no_scores():
    text = as_text(synthetic_logs(wells=("A", "B")).drop(columns="FORCE_2020_LITHOFACIES_LITHOLOGY"))
    rows = collect(workflow.classify(logs=text))
    assert not [row for row in rows if row[0] == "score"]
    assert [row for row in rows if row[0] == "progress"][-1][3] == 2
    assert all(row[5] == -1 for row in rows if row[0] == "depth")


def test_predict_table_returns_csv():
    text = as_text(synthetic_logs(wells=("A",)))
    table = asyncio.run(workflow.predict_table(logs=text, include_probabilities=True))
    lines = table.splitlines()
    assert len(lines) == 301 and lines[0].split(",")[:3] == ["WELL", "DEPTH_MD", "LITHOLOGY"]
    assert len(lines[0].split(",")) == 6 + 12


def test_example_logs():
    assert workflow.example_logs("blind").count("\n") == 11684
    with pytest.raises(ValueError, match="sample"):
        workflow.example_logs("nothing")


def test_train_streams_progress_scores_and_a_usable_model():
    text = as_text(synthetic_logs())
    rows = collect(workflow.train(logs=text, n_estimators=30, min_child_samples=10, stride=1, seed=1))
    assert typed(rows, "train")
    kinds = [row[0] for row in rows]
    assert kinds == ["progress"] * 2 + ["split", "score", "score", "model"]
    split = json.loads(rows[2][4])
    assert set(split["train_wells"]).isdisjoint(split["test_wells"])
    lightgbm, benchmark = rows[3], rows[4]
    assert lightgbm[4] == "LightGBM" and benchmark[4] == "Majority class"
    assert lightgbm[2] > benchmark[2]
    model = rows[5][4]
    scored = collect(workflow.classify(logs=text, model_text=model))
    assert [row for row in scored if row[0] == "score"][0][4] > 0.9


def test_train_with_separate_test_logs():
    train_text = as_text(synthetic_logs(wells=("A", "B", "C")))
    test_text = as_text(synthetic_logs(wells=("D",), seed=5))
    rows = collect(workflow.train(logs=train_text, test_logs=test_text, n_estimators=10, min_child_samples=10, stride=1))
    assert json.loads(rows[-4][4])["test_wells"] == ["D"]


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.train(n_estimators=0), "n_estimators"),
        (lambda: workflow.train(learning_rate=float("nan")), "learning_rate"),
        (lambda: workflow.train(holdout_share=1.0), "holdout_share"),
        (lambda: workflow.train(logs="DEPTH_MD,GR\n" + "".join(f"{i},50\n" for i in range(40))), "no FORCE_2020"),
        (lambda: workflow.train(logs=as_text(synthetic_logs()), test_logs=as_text(synthetic_logs(wells=("A",)))), "both"),
        (lambda: workflow.classify(logs="a,b\n1,2"), "DEPTH_MD"),
        (lambda: workflow.classify(model_text="tree\nbroken"), "LightGBM"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        collect(call())


def test_an_error_in_the_thread_reaches_the_caller():
    def failing():
        yield 1
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        collect(workflow._from_thread(failing()))
