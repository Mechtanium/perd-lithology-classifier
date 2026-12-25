"""Lithology classification from wireline logs as a PERD workflow.

Four operations serve the LightGBM classifier of Wisnu Anugrah Pratama's ZC2026 project. ``classify`` predicts the lithology at all depths of a log table and scores it against an interpreted column. ``predict_table`` returns the predictions as CSV text. ``train`` fits a new model with validation by well. ``example_logs`` returns the bundled samples. The method itself lives in ``lithology_classifier.py``.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamOutput, workflow

from user_files import table_of


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


async def _from_thread(items: Iterator[Any], cancelled: threading.Event | None = None) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = cancelled or threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _classify_rows(logs: str, model_text: str) -> Iterator[tuple]:
    import numpy as np

    import lithology_classifier as lc

    frame = lc.read_logs(logs or lc.sample_text("blind"))
    booster = lc.load_model(model_text)
    wells = sorted(frame[lc.WELL_COL].unique())
    predictions = []
    for number, well in enumerate(wells, 1):
        predictions.append(lc.classify(frame[frame[lc.WELL_COL] == well], booster))
        yield "progress", str(well), number / len(wells), number, 0.0, len(wells), 0.0
    truth = np.concatenate([p.truth for p in predictions])
    predicted = np.concatenate([p.classes for p in predictions])
    if (truth >= 0).any():
        model = lc.scores(truth, predicted)
        shale = lc.scores(truth, np.full(len(truth), lc.SHALE))
        yield "score", "LightGBM", model["penalty"], model["rows"], model["accuracy"], 0, model["macro_f1"]
        yield "score", "Always Shale", shale["penalty"], shale["rows"], shale["accuracy"], 0, shale["macro_f1"]
    total = len(predicted)
    known = truth >= 0
    for k, name in enumerate(lc.CLASS_NAMES):
        n_pred, n_true = int((predicted == k).sum()), int((truth == k).sum())
        recall = float((predicted[truth == k] == k).mean()) if n_true else 0.0
        true_share = 100.0 * n_true / max(1, int(known.sum()))
        yield "class", name, 100.0 * n_pred / total, n_pred, true_share, n_true, recall
    for p in predictions:
        for i in range(len(p.depths)):
            gamma = float(p.gamma_ray[i]) if math.isfinite(p.gamma_ray[i]) else 0.0
            yield "depth", str(p.wells[i]), float(p.depths[i]), int(p.classes[i]), float(p.confidence[i]), int(p.truth[i]), gamma


@workflow.output_stream
async def classify(logs: str = "", model_text: str = "", data: WorkflowData = None) -> WorkflowStreamOutput[str, str, float, int, float, int, float]:
    """Predict the lithology at all depths of a log table, and score it when an interpreted column is present.

    ``logs`` is CSV text with a ``DEPTH_MD`` column and the curves GR, RHOB, NPHI, DTC, RDEP, RMED, RSHA, PEF, CALI, BS, SP, DRHO and ROP, any of which may be missing. A ``WELL`` column separates wells, and a ``FORCE_2020_LITHOFACIES_LITHOLOGY`` column adds the interpreted lithology. Empty, it stands for the bundled hidden-test well 16/2-7, which the model never saw. ``model_text`` is a model from ``train``, and empty means the bundled model.

    The answers are rows of seven fields, and field 0 names their kind.

    - ``("progress", well, share done, wells done, 0, wells, 0)``
    - ``("score", model, penalty, rows, accuracy, 0, macro F1)`` for LightGBM and the always-shale benchmark
    - ``("class", lithology, predicted share %, predicted rows, interpreted share %, interpreted rows, recall)``
    - ``("depth", well, depth in m, predicted class, confidence, interpreted class or -1, gamma ray)``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``logs``.
    """
    logs = await asyncio.to_thread(table_of, logs, data)
    if not isinstance(logs, str) or not isinstance(model_text, str):
        raise ValueError("logs and model_text must be text.")
    async for row in _from_thread(_classify_rows(logs, model_text)):
        yield row


@workflow.unary
async def predict_table(logs: str = "", include_probabilities: bool = False, model_text: str = "", data: WorkflowData = None) -> str:
    """Predict the lithology of a log table and return CSV text with one row per depth.

    The columns are WELL, DEPTH_MD, LITHOLOGY, CLASS_INDEX, FORCE_CODE and CONFIDENCE, followed by one probability per lithology with ``include_probabilities``. ``logs`` and ``model_text`` work as in ``classify``.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``logs``.
    """
    logs = await asyncio.to_thread(table_of, logs, data)

    def work() -> str:
        import lithology_classifier as lc

        frame = lc.read_logs(logs or lc.sample_text("blind"))
        return lc.prediction_csv(lc.classify(frame, lc.load_model(model_text)), include_probabilities)

    return await asyncio.to_thread(work)


@workflow.unary
def example_logs(kind: str = "blind") -> str:
    """The CSV text of a bundled sample of the FORCE 2020 data.

    ``"blind"`` is hidden-test well 16/2-7 with 11,683 depths, which the bundled model never saw. ``"training"`` holds the four training wells 16/2-6, 16/4-1, 16/8-1 and 16/11-1 ST3 with 44,843 depths. Both carry the interpreted lithology.
    """
    import lithology_classifier as lc

    return lc.sample_text(kind)


def _train_rows(logs: str, test_logs: str, params: dict, stride: int, holdout_share: float, seed: int, cancelled: threading.Event) -> Iterator[tuple]:
    import lithology_classifier as lc

    if logs:
        frame = lc.read_logs(logs)
        if lc.TARGET_COL not in frame.columns:
            raise ValueError(f"The training logs have no {lc.TARGET_COL} column, so there is nothing to learn from.")
        if test_logs:
            train_frame, test_frame = frame, lc.read_logs(test_logs)
        else:
            train_frame, test_frame = lc.split_wells(frame, holdout_share, seed)
    else:
        train_frame = lc.read_logs(lc.sample_text("training"))
        test_frame = lc.read_logs(test_logs or lc.sample_text("blind"))
    overlap = set(train_frame[lc.WELL_COL]) & set(test_frame[lc.WELL_COL])
    if overlap:
        raise ValueError(f"Well {sorted(overlap)[0]} is in both the training and the test logs. Keep the wells apart.")
    for item in lc.train(train_frame, test_frame, params, stride=stride, seed=seed, stop=cancelled.is_set):
        if isinstance(item, lc.Progress):
            yield "progress", item.iteration, item.penalty, item.accuracy, ""
        else:
            split = {
                "train_wells": item.train_wells,
                "test_wells": item.test_wells,
                "train_rows": item.train_rows,
                "majority_class": lc.CLASS_NAMES[item.benchmark_class],
            }
            yield "split", item.train_rows, 0.0, 0.0, json.dumps(split)
            s, b = item.scores, item.benchmark
            yield "score", s["rows"], s["penalty"], s["accuracy"], "LightGBM"
            yield "score", b["rows"], b["penalty"], b["accuracy"], "Majority class"
            yield "model", item.booster.num_trees(), s["macro_f1"], b["macro_f1"], item.model_text()


@workflow.output_stream
async def train(
    logs: str = "",
    test_logs: str = "",
    n_estimators: int = 500,
    learning_rate: float = 0.03277702274869302,
    num_leaves: int = 31,
    min_child_samples: int = 200,
    colsample_bytree: float = 0.8,
    stride: int = 5,
    holdout_share: float = 0.25,
    seed: int = 42,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, str]:
    """Train a LightGBM lithology model with validation by well and score it on wells it never saw.

    ``logs`` is CSV text as in ``classify``, with the interpreted lithology. ``test_logs`` holds the test wells. Without them, ``holdout_share`` of the wells of ``logs`` test the model. With both empty, the four bundled training wells train the model and the bundled blind well tests it. The defaults are the hyperparameters that the original notebook chose by cross-validation. Features are computed per well before every ``stride``-th sample is kept.

    The test wells are scored during the training only for display. Choosing the number of rounds from these scores would make them optimistic.

    The answers are rows of five fields, and field 0 names their kind.

    - ``("progress", round, test penalty, test accuracy, "")``
    - ``("split", training rows, 0, 0, wells as JSON)``
    - ``("score", test rows, penalty, accuracy, model)`` for ``"LightGBM"`` and the ``"Majority class"`` benchmark
    - ``("model", trees, macro F1, benchmark macro F1, model text)``, the model for ``classify``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``logs``.
    """
    logs = await asyncio.to_thread(table_of, logs, data)
    _check("n_estimators", n_estimators, 1, 3000)
    _check("learning_rate", learning_rate, 0.001, 1.0)
    _check("num_leaves", num_leaves, 2, 1024)
    _check("min_child_samples", min_child_samples, 1, 100000)
    _check("colsample_bytree", colsample_bytree, 0.05, 1.0)
    _check("stride", stride, 1, 1000)
    _check("holdout_share", holdout_share, 0.05, 0.9)
    _check("seed", seed, 0, 2**31 - 1)
    params = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "num_leaves": int(num_leaves),
        "min_child_samples": int(min_child_samples),
        "colsample_bytree": float(colsample_bytree),
    }
    cancelled = threading.Event()
    rows = _train_rows(logs, test_logs, params, int(stride), float(holdout_share), int(seed), cancelled)
    async for row in _from_thread(rows, cancelled):
        yield row
