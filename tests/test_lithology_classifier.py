"""Tests of the method in lithology_classifier.py."""

import numpy as np
import pandas as pd
import pytest

import lithology_classifier as lc
from lithology.metrics import penalty_score


def synthetic_logs(wells=("A", "B", "C", "D"), rows=300, seed=0) -> pd.DataFrame:
    """Logs of a few wells with three lithologies that differ in gamma ray and density."""
    rng = np.random.default_rng(seed)
    frames = []
    for number, well in enumerate(wells):
        lith = np.repeat(rng.choice([30000, 65000, 70000], size=rows // 30), 30)[:rows]
        gr = np.select([lith == 30000, lith == 65000], [35.0, 110.0], 20.0) + rng.normal(0, 5, rows)
        rhob = np.select([lith == 30000, lith == 65000], [2.25, 2.45], 2.65) + rng.normal(0, 0.03, rows)
        frames.append(
            pd.DataFrame(
                {
                    "WELL": well,
                    "DEPTH_MD": 1000 + 50 * number + 0.152 * np.arange(rows),
                    "GR": gr,
                    "RHOB": rhob,
                    "NPHI": 0.3 + rng.normal(0, 0.02, rows),
                    "DTC": 90 + rng.normal(0, 3, rows),
                    "RDEP": np.exp(rng.normal(0, 0.3, rows)),
                    "FORCE_2020_LITHOFACIES_LITHOLOGY": lith,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def as_text(frame: pd.DataFrame, sep: str = ",") -> str:
    return frame.to_csv(index=False, sep=sep)


def test_the_penalty_matches_the_original_metric():
    rng = np.random.default_rng(1)
    truth, predicted = rng.integers(0, 12, 500), rng.integers(0, 12, 500)
    assert lc.penalty(truth, predicted) == pytest.approx(penalty_score(truth, predicted, lc.PENALTY))
    assert lc.penalty(truth, truth) == 0.0
    assert np.allclose(lc.PENALTY, lc.PENALTY.T) and np.all(np.diag(lc.PENALTY) == 0)


@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_read_logs_accepts_the_usual_separators(sep):
    frame = lc.read_logs(as_text(synthetic_logs(), sep))
    assert len(frame) == 1200 and set(frame["WELL"]) == {"A", "B", "C", "D"}
    assert lc.labels_of(frame).min() >= 0


def test_read_logs_accepts_lithology_names_and_a_missing_well_column():
    frame = synthetic_logs(wells=("A",)).drop(columns="WELL")
    frame["FORCE_2020_LITHOFACIES_LITHOLOGY"] = frame["FORCE_2020_LITHOFACIES_LITHOLOGY"].map({30000: "Sandstone", 65000: "shale", 70000: "Limestone"})
    read = lc.read_logs(as_text(frame))
    assert set(read["WELL"]) == {"WELL-1"}
    assert set(lc.labels_of(read)) <= {0, 2, 5}


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("GR,RHOB\n1,2\n", "DEPTH_MD"),
        ("DEPTH_MD,FOO\n1,2\n", "none of the curves"),
        ("DEPTH_MD,GR\n1,2\n2,3\n", "at least 15"),
        ("DEPTH_MD,GR\n" + "1,2\n" * 20, "repeat"),
    ],
)
def test_read_logs_refuses_bad_tables(text, message):
    with pytest.raises(ValueError, match=message):
        lc.read_logs(text)


def test_read_logs_refuses_unknown_lithologies():
    frame = synthetic_logs(wells=("A",))
    frame["FORCE_2020_LITHOFACIES_LITHOLOGY"] = frame["FORCE_2020_LITHOFACIES_LITHOLOGY"].astype(object)
    frame.loc[0, "FORCE_2020_LITHOFACIES_LITHOLOGY"] = "Granite"
    with pytest.raises(ValueError, match="Granite"):
        lc.read_logs(as_text(frame))


def test_split_wells_keeps_wells_apart():
    frame = lc.read_logs(as_text(synthetic_logs()))
    train, test = lc.split_wells(frame, 0.25, seed=3)
    assert set(train["WELL"]).isdisjoint(test["WELL"]) and test["WELL"].nunique() == 1
    with pytest.raises(ValueError, match="single well"):
        lc.split_wells(frame[frame["WELL"] == "A"], 0.25, seed=3)


def test_training_learns_the_synthetic_lithologies_and_beats_the_benchmark():
    frame = lc.read_logs(as_text(synthetic_logs()))
    train, test = lc.split_wells(frame, 0.25, seed=0)
    items = list(lc.train(train, test, {"n_estimators": 40, "min_child_samples": 10}, stride=1, report_every=10))
    progress, fitted = items[:-1], items[-1]
    assert [p.iteration for p in progress] == [10, 20, 30, 40]
    assert isinstance(fitted, lc.Fitted)
    assert fitted.scores["accuracy"] > 0.9 and fitted.scores["penalty"] > fitted.benchmark["penalty"]
    assert fitted.test_wells == sorted(test["WELL"].unique())
    model = lc.load_model(fitted.model_text())
    prediction = lc.classify(test, model)
    assert lc.scores(prediction.truth, prediction.classes)["accuracy"] == pytest.approx(fitted.scores["accuracy"])


def test_training_repeats_itself_for_one_seed():
    frame = lc.read_logs(as_text(synthetic_logs()))
    train, test = lc.split_wells(frame, 0.25, seed=0)
    settings = {"n_estimators": 10, "min_child_samples": 10}
    first = list(lc.train(train, test, settings, stride=2, seed=7))[-1]
    second = list(lc.train(train, test, settings, stride=2, seed=7))[-1]
    assert first.booster.model_to_string() == second.booster.model_to_string()


def test_training_stops_when_asked():
    frame = lc.read_logs(as_text(synthetic_logs()))
    train, test = lc.split_wells(frame, 0.25, seed=0)
    items = list(lc.train(train, test, {"n_estimators": 200, "min_child_samples": 10}, stride=1, stop=lambda: True))
    assert not any(isinstance(item, lc.Fitted) for item in items)


def test_load_model_refuses_other_text():
    with pytest.raises(ValueError, match="not a LightGBM model|damaged"):
        lc.load_model("not a model")
    with pytest.raises(ValueError, match="damaged"):
        lc.load_model(lc.PACKED_PREFIX + "%%%")


def test_the_bundled_model_reproduces_the_published_score_of_well_16_2_7():
    """The original notebook lists a penalty of -0.610 and an accuracy of 0.774 for this hidden-test well."""
    frame = lc.read_logs(lc.sample_text("blind"))
    prediction = lc.classify(frame)
    s = lc.scores(prediction.truth, prediction.classes)
    assert s["rows"] == 11683
    assert s["penalty"] == pytest.approx(-0.610, abs=0.0005)
    assert s["accuracy"] == pytest.approx(0.774, abs=0.0005)
    shale = lc.scores(prediction.truth, np.full(s["rows"], lc.SHALE))
    assert s["penalty"] > shale["penalty"]
    text = lc.prediction_csv(prediction, include_probabilities=True)
    assert text.splitlines()[0].startswith("WELL,DEPTH_MD,LITHOLOGY") and len(text.splitlines()) == 11684


def test_the_samples_are_bundled():
    assert lc.sample_text("training").startswith("WELL,DEPTH_MD")
    with pytest.raises(ValueError, match="blind, training"):
        lc.sample_text("other")
