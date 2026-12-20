"""Lithology classification from wireline logs with LightGBM.

This module wraps the ``lithology`` package of the original project by Wisnu Anugrah Pratama. It reads log tables, classifies them with the bundled LightGBM model, scores the predictions with the FORCE 2020 penalty matrix and trains new models with validation by well. It runs without PERD.

The bundled model is the one of the original notebook, retrained with its tuned hyperparameters on every fifth sample of the 98 FORCE 2020 training wells. It scores a penalty of -0.5782 and an accuracy of 77.2 % on the 10 hidden-test wells, as the original README reports.

Run ``python lithology_classifier.py rebuild --data DIR`` with the FORCE 2020 files in ``DIR`` to rebuild the bundled model and repeat that check.
"""

from __future__ import annotations

import base64
import binascii
import csv
import functools
import gzip
import io
import json
import lzma
import math
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np

from lithology.config import (
    CLASS_NAMES,
    CLASS_TO_CODE,
    CODE_TO_CLASS,
    DEPTH_COL,
    MODEL_INPUT_CURVES,
    N_CLASSES,
    TARGET_COL,
    WELL_COL,
)

if TYPE_CHECKING:  # pragma: no cover
    import lightgbm
    import pandas as pd

ROOT = Path(__file__).resolve().parent
BUNDLED = ROOT / "bundled"
MODEL_FILE = BUNDLED / "lightgbm_force2020.txt.xz"
BLIND_FILE = BUNDLED / "blind_well_16_2-7.csv.gz"
TRAINING_FILE = BUNDLED / "training_wells.csv.gz"
SAMPLES = {"blind": BLIND_FILE, "training": TRAINING_FILE}

SEED = 42
#: The hyperparameters that the randomised search of the original notebook chose by cross-validation on the training wells.
BEST_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.03277702274869302,
    "num_leaves": 31,
    "min_child_samples": 200,
    "subsample": 1.0,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}
#: Rows of the training wells kept for the final fit of the original notebook (every fifth sample of each well).
FINAL_STRIDE = 5
MIN_ROWS_PER_WELL = 15
MAX_ROWS = 400_000
SHALE = CODE_TO_CLASS[65000]
#: Prefix of a model text that is xz-compressed and base64-encoded, the form that ``Fitted.model_text`` returns.
PACKED_PREFIX = "lgbm-xz-b64:"

#: Scores of the original model on the 10 hidden-test wells, from the README of the original project.
PUBLISHED = {"penalty": -0.5782, "accuracy": 0.7717, "macro_f1": 0.4934}
#: Scores on the 10 hidden-test wells measured for this rework, with the full FORCE 2020 data.
MEASURED = {
    "lightgbm_seed_42": {"penalty": -0.5782, "accuracy": 0.7717, "macro_f1": 0.4934},
    "lightgbm_seeds_1_2_3": {"penalty": (-0.5805, -0.5657), "accuracy": (0.7717, 0.7787)},
    "logistic_regression": {"penalty": -0.6403, "accuracy": 0.7593, "macro_f1": 0.4592},
    "always_shale": {"penalty": -1.3080, "accuracy": 0.5868, "macro_f1": 0.0672},
}

#: The FORCE 2020 penalty matrix, indexed as ``PENALTY[true class, predicted class]``.
PENALTY = np.array(
    [
        [0.0, 2.0, 3.5, 3.0, 3.75, 3.5, 3.5, 4.0, 4.0, 2.5, 3.875, 3.25],
        [2.0, 0.0, 2.375, 2.75, 4.0, 3.75, 3.75, 3.875, 4.0, 3.0, 3.75, 3.0],
        [3.5, 2.375, 0.0, 2.0, 3.5, 3.5, 3.75, 4.0, 4.0, 2.75, 3.25, 3.0],
        [3.0, 2.75, 2.0, 0.0, 2.5, 2.0, 2.25, 4.0, 4.0, 3.375, 3.75, 3.25],
        [3.75, 4.0, 3.5, 2.5, 0.0, 2.625, 2.875, 3.75, 3.25, 3.0, 4.0, 3.625],
        [3.5, 3.75, 3.5, 2.0, 2.625, 0.0, 1.375, 4.0, 3.75, 3.5, 4.0, 3.625],
        [3.5, 3.75, 3.75, 2.25, 2.875, 1.375, 0.0, 4.0, 3.75, 3.125, 4.0, 3.75],
        [4.0, 3.875, 4.0, 4.0, 3.75, 4.0, 4.0, 0.0, 2.75, 3.75, 3.75, 4.0],
        [4.0, 4.0, 4.0, 4.0, 3.25, 3.75, 3.75, 2.75, 0.0, 4.0, 4.0, 3.875],
        [2.5, 3.0, 2.75, 3.375, 3.0, 3.5, 3.125, 3.75, 4.0, 0.0, 2.5, 3.25],
        [3.875, 3.75, 3.25, 3.75, 4.0, 4.0, 4.0, 3.75, 4.0, 2.5, 0.0, 4.0],
        [3.25, 3.0, 3.0, 3.25, 3.625, 3.625, 3.75, 4.0, 3.875, 3.25, 4.0, 0.0],
    ]
)

_NAME_TO_CLASS = {name.lower(): index for index, name in enumerate(CLASS_NAMES)}


# ------------------------------------------------------------------- reading
def sample_text(kind: str = "blind") -> str:
    """The CSV text of a bundled sample.

    ``"blind"`` is hidden-test well 16/2-7, which the bundled model never saw. ``"training"`` holds four of the training wells, 16/2-6, 16/4-1, 16/8-1 and 16/11-1 ST3.
    """
    if kind not in SAMPLES:
        raise ValueError(f"The sample must be one of {', '.join(SAMPLES)}, not {kind!r}.")
    return gzip.decompress(SAMPLES[kind].read_bytes()).decode("utf-8")


def read_logs(text: str) -> "pd.DataFrame":
    """Read a table of wireline logs from CSV text and check it.

    The table needs a ``DEPTH_MD`` column in metres and at least one of the curves in ``MODEL_INPUT_CURVES``. A ``WELL`` column separates several wells, and a missing one makes all rows a single well. A ``FORCE_2020_LITHOFACIES_LITHOLOGY`` column with FORCE codes or lithology names adds the interpreted lithology, so the predictions can be scored. Commas, semicolons and tabs work as separators.
    """
    import pandas as pd

    if not isinstance(text, str) or not text.strip():
        raise ValueError("The log table is empty. Pass CSV text with a DEPTH_MD column and some log curves.")
    head = text.lstrip()[:4096].splitlines()[0]
    separator = max(",;\t", key=head.count)
    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator, low_memory=False)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"The log table is not valid CSV ({error}). Check the separator and the quoting.") from None
    frame.columns = [str(name).strip().upper() for name in frame.columns]
    target = TARGET_COL.upper()
    if target in frame.columns:
        frame = frame.rename(columns={target: TARGET_COL})
    if DEPTH_COL not in frame.columns:
        raise ValueError(f"The log table has no {DEPTH_COL} column. Name the measured depth column {DEPTH_COL}.")
    curves = [name for name in MODEL_INPUT_CURVES if name in frame.columns]
    if not curves:
        raise ValueError(f"The log table has none of the curves {', '.join(MODEL_INPUT_CURVES)}. Rename the columns to these names.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"The log table has {len(frame):,} rows, more than the limit of {MAX_ROWS:,}. Split it into smaller tables.")
    if WELL_COL not in frame.columns:
        frame[WELL_COL] = "WELL-1"
    frame[WELL_COL] = frame[WELL_COL].astype(str).str.strip()
    frame[DEPTH_COL] = pd.to_numeric(frame[DEPTH_COL], errors="coerce")
    if frame[DEPTH_COL].isna().any():
        raise ValueError(f"{int(frame[DEPTH_COL].isna().sum())} rows have no numeric {DEPTH_COL}. Remove them or fill in the depth.")
    if frame.duplicated([WELL_COL, DEPTH_COL]).any():
        raise ValueError(f"Some depths repeat inside a well. Keep one row per {DEPTH_COL} and well.")
    counts = frame.groupby(WELL_COL).size()
    short = counts[counts < MIN_ROWS_PER_WELL]
    if len(short):
        raise ValueError(f"Well {short.index[0]} has only {int(short.iloc[0])} rows. The features need at least {MIN_ROWS_PER_WELL} consecutive samples per well, and 61 or more work better.")
    if TARGET_COL in frame.columns:
        frame[TARGET_COL] = _label_codes(frame[TARGET_COL])
    keep = [WELL_COL, DEPTH_COL, *curves] + ([TARGET_COL] if TARGET_COL in frame.columns else [])
    return frame[keep]


def _label_codes(column: "pd.Series") -> "pd.Series":
    """FORCE codes of a lithology column given as codes or names. Blank cells become missing."""
    import pandas as pd

    codes = []
    for value in column:
        if value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "":
            codes.append(np.nan)
            continue
        text = str(value).strip()
        try:
            number = int(float(text))
        except ValueError:
            number = None
        if number in CODE_TO_CLASS:
            codes.append(number)
        elif text.lower() in _NAME_TO_CLASS:
            codes.append(CLASS_TO_CODE[_NAME_TO_CLASS[text.lower()]])
        else:
            raise ValueError(f"The lithology {text!r} is unknown. Use a FORCE 2020 code such as 65000 or a name such as Shale.")
    return pd.Series(codes, index=column.index, dtype="float64")


def labels_of(frame: "pd.DataFrame") -> np.ndarray:
    """Class indices of the interpreted lithology, with -1 where it is missing or absent."""
    if TARGET_COL not in frame.columns:
        return np.full(len(frame), -1, dtype=int)
    codes = frame[TARGET_COL].to_numpy()
    return np.array([CODE_TO_CLASS.get(int(c), -1) if not math.isnan(c) else -1 for c in codes], dtype=int)


def feature_matrix(frame: "pd.DataFrame", features: list[str] | None = None) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """The prepared frame, sorted by well and depth, and its float32 feature matrix."""
    from lithology.features import FEATURES_LOGS_DEPTH
    from lithology.modeling import build_feature_matrix

    return build_feature_matrix(frame, features or FEATURES_LOGS_DEPTH)


# ------------------------------------------------------------------- the model
@functools.lru_cache(maxsize=1)
def _bundled_text() -> str:
    return lzma.decompress(MODEL_FILE.read_bytes()).decode("utf-8")


def load_model(text: str = "") -> "lightgbm.Booster":
    """A LightGBM booster from model text, or the bundled model for an empty text.

    The text is the native LightGBM text format, or that format compressed with xz and encoded in base64 after the prefix ``lgbm-xz-b64:``, as ``train`` returns it. It holds numbers only, so loading it cannot run code.
    """
    import lightgbm as lgb

    source = text.strip() or _bundled_text()
    if source.startswith(PACKED_PREFIX):
        try:
            source = lzma.decompress(base64.b64decode(source[len(PACKED_PREFIX) :], validate=True)).decode("utf-8")
        except (binascii.Error, lzma.LZMAError, UnicodeDecodeError):
            raise ValueError("The packed model text is damaged. Pass the whole text that the train operation returned.") from None
    try:
        booster = lgb.Booster(model_str=source)
    except lgb.basic.LightGBMError as error:
        raise ValueError(f"The model text is not a LightGBM model ({str(error)[:200]}). Pass the text that the train operation returned, or leave it empty for the bundled model.") from None
    if booster.num_model_per_iteration() != N_CLASSES:
        raise ValueError(f"The model predicts {booster.num_model_per_iteration()} classes instead of {N_CLASSES}. Use a model from the train operation.")
    from lithology.features import FEATURES_LOGS_DEPTH

    if booster.feature_name() != FEATURES_LOGS_DEPTH:
        raise ValueError("The model uses other features than this workflow. Use a model from the train operation.")
    return booster


@dataclass
class Prediction:
    """Predictions for a log table, sorted by well and depth."""

    wells: np.ndarray
    depths: np.ndarray
    probabilities: np.ndarray
    truth: np.ndarray
    gamma_ray: np.ndarray

    @property
    def classes(self) -> np.ndarray:
        return self.probabilities.argmax(axis=1)

    @property
    def confidence(self) -> np.ndarray:
        return self.probabilities.max(axis=1)


def classify(frame: "pd.DataFrame", booster: "lightgbm.Booster | None" = None) -> Prediction:
    """Classify all depths of a log table from ``read_logs``."""
    booster = booster or load_model()
    prepared, matrix = feature_matrix(frame, booster.feature_name())
    probabilities = np.asarray(booster.predict(matrix), dtype=float).reshape(len(prepared), N_CLASSES)
    return Prediction(
        wells=prepared[WELL_COL].to_numpy(dtype=str),
        depths=prepared[DEPTH_COL].to_numpy(dtype=float),
        probabilities=probabilities,
        truth=labels_of(prepared),
        gamma_ray=prepared["GR"].to_numpy(dtype=float),
    )


def prediction_csv(prediction: Prediction, include_probabilities: bool = False) -> str:
    """The predictions as CSV text, one row per depth."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    header = [WELL_COL, DEPTH_COL, "LITHOLOGY", "CLASS_INDEX", "FORCE_CODE", "CONFIDENCE"]
    if include_probabilities:
        header += [f"P_{name.upper().replace('/', '_')}" for name in CLASS_NAMES]
    writer.writerow(header)
    for i, k in enumerate(prediction.classes):
        row = [prediction.wells[i], f"{prediction.depths[i]:.3f}", CLASS_NAMES[k], int(k), CLASS_TO_CODE[int(k)], f"{prediction.confidence[i]:.4f}"]
        if include_probabilities:
            row += [f"{p:.4f}" for p in prediction.probabilities[i]]
        writer.writerow(row)
    return out.getvalue()


# ------------------------------------------------------------------- scores
def penalty(truth: np.ndarray, predicted: np.ndarray) -> float:
    """The FORCE 2020 score, the negative mean penalty. Zero is perfect and -4 is the worst."""
    truth, predicted = np.asarray(truth, dtype=int), np.asarray(predicted, dtype=int)
    return float(-PENALTY[truth, predicted].mean())


def scores(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Penalty score, accuracy and macro F1 over the rows with an interpreted lithology."""
    from sklearn.metrics import f1_score

    truth, predicted = np.asarray(truth, dtype=int), np.asarray(predicted, dtype=int)
    known = truth >= 0
    if not known.any():
        raise ValueError("No row has an interpreted lithology, so there is nothing to score.")
    t, p = truth[known], predicted[known]
    return {
        "penalty": penalty(t, p),
        "accuracy": float((t == p).mean()),
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "rows": int(known.sum()),
    }


def majority_class(labels: np.ndarray) -> int:
    """The most frequent class of the training labels, the simplest benchmark."""
    labels = np.asarray(labels, dtype=int)
    labels = labels[labels >= 0]
    return int(np.bincount(labels, minlength=N_CLASSES).argmax()) if len(labels) else SHALE


# ------------------------------------------------------------------- training
@dataclass
class Progress:
    """The held-out scores after some boosting rounds."""

    iteration: int
    penalty: float
    accuracy: float


@dataclass
class Fitted:
    """A finished training with its held-out scores and the majority-class benchmark."""

    booster: "lightgbm.Booster"
    scores: dict[str, float]
    benchmark: dict[str, float]
    benchmark_class: int
    train_rows: int
    train_wells: list[str] = field(default_factory=list)
    test_wells: list[str] = field(default_factory=list)

    def model_text(self) -> str:
        """The model as xz-compressed LightGBM text in base64, which ``load_model`` reads."""
        packed = lzma.compress(self.booster.model_to_string().encode("utf-8"), preset=6)
        return PACKED_PREFIX + base64.b64encode(packed).decode("ascii")


def split_wells(frame: "pd.DataFrame", share: float, seed: int) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Hold out a share of the wells, so no well is in both parts."""
    wells = sorted(frame[WELL_COL].unique())
    if len(wells) < 2:
        raise ValueError("The training table has a single well, so no well is left for testing. Add wells or pass test logs.")
    count = min(len(wells) - 1, max(1, round(share * len(wells))))
    held = set(np.random.default_rng(seed).choice(wells, size=count, replace=False))
    is_test = frame[WELL_COL].isin(held)
    return frame[~is_test], frame[is_test]


def lightgbm_params(params: dict[str, Any], seed: int, threads: int = 0) -> dict[str, Any]:
    """The native LightGBM parameters of the sklearn estimator in ``lithology.modeling``."""
    p = {**BEST_PARAMS, **params}
    return {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "learning_rate": p["learning_rate"],
        "num_leaves": p["num_leaves"],
        "min_child_samples": p["min_child_samples"],
        "subsample": p["subsample"],
        "subsample_freq": 1,
        "colsample_bytree": p["colsample_bytree"],
        "reg_lambda": p["reg_lambda"],
        "reg_alpha": 0.0,
        "min_child_weight": 1e-3,
        "min_split_gain": 0.0,
        "max_depth": -1,
        "subsample_for_bin": 200000,
        "seed": seed,
        "num_threads": threads,
        "verbose": -1,
    }


def train(
    train_frame: "pd.DataFrame",
    test_frame: "pd.DataFrame",
    params: dict[str, Any] | None = None,
    stride: int = FINAL_STRIDE,
    seed: int = SEED,
    report_every: int = 25,
    stop: Callable[[], bool] | None = None,
) -> Iterator[Progress | Fitted]:
    """Train LightGBM on one log table and score it on another, with progress along the way.

    The features are computed per well before every ``stride``-th sample is kept, as in the original notebook. The test table is scored in full. The generator yields ``Progress`` items every ``report_every`` rounds and a ``Fitted`` item at the end.
    """
    import lightgbm as lgb

    params = {**BEST_PARAMS, **(params or {})}
    if stride < 1:
        raise ValueError("The stride must be 1 or more.")
    from lithology.config import WELL_COL as W

    prepared, matrix = feature_matrix(train_frame)
    labels = labels_of(prepared)
    keep = ((prepared.groupby(W).cumcount() % stride == 0).to_numpy()) & (labels >= 0)
    if keep.sum() < 100:
        raise ValueError(f"Only {int(keep.sum())} labelled training rows remain after the stride of {stride}. Add labelled rows or lower the stride.")
    test_prepared, test_matrix = feature_matrix(test_frame)
    test_labels = labels_of(test_prepared)
    if not (test_labels >= 0).any():
        raise ValueError(f"The test logs have no {TARGET_COL} column with lithologies, so they cannot be scored.")
    known = test_labels >= 0
    test_x, test_y = test_matrix[known], test_labels[known]

    data = lgb.Dataset(matrix[keep], label=labels[keep], free_raw_data=True)
    updates: queue.Queue = queue.Queue()
    cancelled = threading.Event()
    rounds = int(params["n_estimators"])

    def report(env: Any) -> None:
        if cancelled.is_set() or (stop is not None and stop()):
            cancelled.set()
            raise lgb.callback.EarlyStopException(env.iteration, [])
        done = env.iteration + 1
        if done % report_every == 0 or done == rounds:
            predicted = env.model.predict(test_x, num_iteration=done).argmax(axis=1)
            updates.put(Progress(done, penalty(test_y, predicted), float((predicted == test_y).mean())))

    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            outcome["booster"] = lgb.train(lightgbm_params(params, seed), data, num_boost_round=rounds, callbacks=[report])
        except BaseException as error:  # handed to the caller below
            outcome["error"] = error
        finally:
            updates.put(None)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while (item := updates.get()) is not None:
            yield item
    finally:
        cancelled.set()
        thread.join()
    if "error" in outcome:
        raise outcome["error"]
    if stop is not None and stop():
        return
    booster = outcome["booster"]
    predicted = booster.predict(test_x).argmax(axis=1)
    benchmark_class = majority_class(labels[keep])
    yield Fitted(
        booster=booster,
        scores=scores(test_y, predicted),
        benchmark=scores(test_y, np.full(len(test_y), benchmark_class)),
        benchmark_class=benchmark_class,
        train_rows=int(keep.sum()),
        train_wells=sorted(prepared[W].unique().tolist()),
        test_wells=sorted(test_prepared[W].unique().tolist()),
    )


# ------------------------------------------------------------------- rebuild
def rebuild(data: Path, output: Path | None = None, seed: int = SEED) -> dict[str, Any]:
    """Retrain the bundled model on the full FORCE 2020 data and score the two blind sets.

    ``data`` holds ``train.csv``, ``hidden_test.csv``, ``leaderboard_test_features.csv`` and ``leaderboard_test_target.csv`` of the competition repository.
    """
    import pandas as pd

    data = Path(data)
    train_raw = pd.read_csv(data / "train.csv", sep=";")
    hidden = pd.read_csv(data / "hidden_test.csv", sep=";")
    features = pd.read_csv(data / "leaderboard_test_features.csv", sep=";")
    target = pd.read_csv(data / "leaderboard_test_target.csv", sep=";")
    leaderboard = features.assign(**{TARGET_COL: target[TARGET_COL].to_numpy()})
    result: dict[str, Any] = {}
    fitted = None
    for item in train(train_raw, hidden, stride=FINAL_STRIDE, seed=seed, report_every=100):
        if isinstance(item, Fitted):
            fitted = item
        else:
            print(f"round {item.iteration}  hidden-test penalty {item.penalty:.4f}", flush=True)
    assert fitted is not None
    result["hidden_test"] = fitted.scores
    result["hidden_test_always_shale"] = fitted.benchmark
    lb = classify(leaderboard, fitted.booster)
    result["leaderboard_test"] = scores(lb.truth, lb.classes)
    if output is not None:
        output.write_bytes(lzma.compress(fitted.booster.model_to_string().encode("utf-8"), preset=9))
    return result


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description="Rebuild the bundled model from the FORCE 2020 data and score it.")
    parser.add_argument("command", choices=["rebuild"])
    parser.add_argument("--data", type=Path, required=True, help="folder with train.csv and the test files")
    parser.add_argument("--output", type=Path, default=None, help="where to write the xz-compressed model text")
    parser.add_argument("--seed", type=int, default=SEED)
    arguments = parser.parse_args()
    print(json.dumps(rebuild(arguments.data, arguments.output, arguments.seed), indent=2))
