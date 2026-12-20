"""The page of the lithology classifier, with the log data and the model on the left.

The Classify tab runs ``classify`` and compares the LightGBM model with an always-shale benchmark. The Train tab runs ``train`` on bundled or uploaded wells, and its model can then classify logs in the first tab.
"""

import csv
import io

import perdlit as pl

from workflow import classify, train

CLASS_NAMES = [
    "Sandstone", "Sandstone/Shale", "Shale", "Marl", "Dolomite", "Limestone",
    "Chalk", "Halite", "Anhydrite", "Tuff", "Coal", "Basement",
]
BUNDLED_SOURCE = "Blind well 16/2-7"
UPLOAD_SOURCE = "Upload CSV"
CURVES = "GR, RHOB, NPHI, DTC, RDEP, RMED, RSHA, PEF, CALI, BS, SP, DRHO, ROP"


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


def rows_of(run: pl.Run, kind: str) -> list:
    return [row for row in run.outputs if isinstance(row, (list, tuple)) and row[0] == kind]


def predictions_csv(run: pl.Run) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["WELL", "DEPTH_MD", "LITHOLOGY", "CONFIDENCE", "INTERPRETED"])
    for _, well, depth, k, confidence, truth, _ in rows_of(run, "depth"):
        writer.writerow([well, f"{depth:.3f}", CLASS_NAMES[k], f"{confidence:.4f}", CLASS_NAMES[truth] if truth >= 0 else ""])
    return out.getvalue().encode()


# --------------------------------------------------------------------- sidebar
logs = ""
with pl.sidebar:
    pl.header("Log data")
    source = pl.radio("Source", [BUNDLED_SOURCE, UPLOAD_SOURCE], key="source")
    if source == UPLOAD_SOURCE:
        uploaded = pl.file_uploader(
            "Log table",
            type=["csv", "txt"],
            key="upload",
            help=f"Columns WELL, DEPTH_MD and any of {CURVES}. A FORCE_2020_LITHOFACIES_LITHOLOGY column adds the interpreted lithology.",
        )
        if uploaded is not None:
            logs = uploaded.read().decode("utf-8", errors="replace")
    else:
        pl.caption("Hidden-test well 16/2-7 of the FORCE 2020 data, 11,683 depths from 704 m to 2,480 m. The bundled model never saw this well.")
    pl.header("Model")
    model_choice = pl.radio("Model", ["Bundled model", "Model from the Train tab"], key="model_choice")

# ------------------------------------------------------------------------ page
pl.title("Lithology classifier")
pl.markdown(
    "Prediction of the **rock type** at all depths of a well from its wireline logs, with a LightGBM model trained on "
    "98 wells of the FORCE 2020 data from the Norwegian North Sea. The model knows twelve lithologies and scores its "
    "errors with the competition penalty matrix, where a score of 0 is perfect and more negative scores are worse."
)

classify_tab, train_tab, about_tab = pl.tabs(["Classify", "Train", "Accuracy"], key="tabs")

with train_tab:
    pl.markdown(
        "Training of a new LightGBM model with the tuned settings of the original notebook. With the bundled data, four "
        "training wells train the model and the blind well 16/2-7 tests it. With an uploaded table, a share of its wells "
        "is held out for the test, so no well is in both parts."
    )
    a, b, c = pl.columns(3)
    n_estimators = a.number_input("Boosting rounds", 1, 3000, 500, 50, key="n_estimators")
    learning_rate = b.number_input("Learning rate", 0.001, 1.0, 0.0328, 0.005, key="learning_rate")
    num_leaves = c.number_input("Leaves per tree", 2, 1024, 31, 1, key="num_leaves")
    d, e, f = pl.columns(3)
    min_child_samples = d.number_input("Minimum rows per leaf", 1, 100000, 200, 10, key="min_child_samples")
    stride = e.number_input("Keep every n-th depth", 1, 1000, 5, 1, key="stride", help="Neighbouring samples are almost identical, so the original thinned them after computing the features.")
    seed = f.number_input("Random seed", 0, 2**31 - 1, 42, 1, key="seed")
    holdout_share = pl.slider("Share of uploaded wells held out", 0.05, 0.9, 0.25, 0.05, key="holdout_share")
    trained = pl.button(
        "Train",
        callable=train,
        kwargs={
            "logs": logs if source == UPLOAD_SOURCE else "",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "stride": stride,
            "holdout_share": holdout_share,
            "seed": seed,
        },
        key="train",
        deadline_s=3600,
        disabled=source == UPLOAD_SOURCE and not logs,
    )
    run_line(trained, "About 45 s on the bundled wells. A table of 100,000 labelled depths takes two to three minutes.")
    pl.progress(trained, total=n_estimators, field=1, where=(0, "progress"))
    columns = pl.columns(4)
    model_row = [(0, "score"), (4, "LightGBM")]
    columns[0].metric("LightGBM penalty", trained, field=2, fmt=".3f", where=model_row)
    columns[1].metric("Majority-class penalty", trained, field=2, fmt=".3f", where=[(0, "score"), (4, "Majority class")])
    columns[2].metric("LightGBM accuracy", trained, field=3, fmt=".1%", where=model_row)
    columns[3].metric("Rounds trained", trained, field=1, where=(0, "progress"))
    pl.caption("Scores on the test wells. The majority-class benchmark predicts the most frequent lithology of the training rows at all depths.")
    pl.line_chart(
        trained,
        x=1,
        y=[2],
        where=(0, "progress"),
        labels=["Boosting round", "Test penalty"],
        legend=["LightGBM"],
        key="train_curve",
    )
    pl.caption("The test wells are scored during the training for display only. Choosing the number of rounds from this curve would make the final score optimistic.")
    pl.feed(trained, fields=[4, 2, 3, 1], labels=["Model", "Penalty", "Accuracy", "Test rows"], where=(0, "score"), height=120, key="train_scores", empty="The scores appear after the training.")
    models = rows_of(trained, "model") if trained.state == "done" else []
    if models:
        pl.download("Download the model", models[-1][4].encode(), filename="lithology_lightgbm.txt", mime="text/plain", key="model_download")

trained_model = rows_of(trained, "model")[-1][4] if trained.state == "done" and rows_of(trained, "model") else ""
use_trained = model_choice == "Model from the Train tab"

with classify_tab:
    if use_trained and not trained_model:
        pl.caption("Train a model in the Train tab first, or choose the bundled model in the sidebar.")
    run = pl.button(
        "Classify",
        callable=classify,
        kwargs={"logs": logs if source == UPLOAD_SOURCE else "", "model_text": trained_model if use_trained else ""},
        key="classify",
        disabled=(source == UPLOAD_SOURCE and not logs) or (use_trained and not trained_model),
    )
    run_line(run, "About 15 s for the bundled well, and about 1 s more per 10,000 depths of an uploaded table.")
    columns = pl.columns(4)
    columns[0].metric("LightGBM penalty", run, field=2, fmt=".3f", where=[(0, "score"), (1, "LightGBM")])
    columns[1].metric("Always-shale penalty", run, field=2, fmt=".3f", where=[(0, "score"), (1, "Always Shale")])
    columns[2].metric("LightGBM accuracy", run, field=4, fmt=".1%", where=[(0, "score"), (1, "LightGBM")])
    columns[3].metric("Always-shale accuracy", run, field=4, fmt=".1%", where=[(0, "score"), (1, "Always Shale")])
    pl.caption(
        "Scores against the interpreted lithology, when the table has one. The benchmark predicts shale, the most common "
        "rock, at all depths. On the 10 hidden-test wells of FORCE 2020 the bundled model scores a penalty of -0.578 and "
        "an accuracy of 77.2 %, against -1.308 and 58.7 % for the benchmark and -0.640 and 75.9 % for a logistic regression."
    )
    pl.subheader("Lithology column")
    pl.line_chart(
        run,
        x=2,
        y=[5, 3],
        where=(0, "depth"),
        labels=["Measured depth (m)", "Class (0 Sandstone, 2 Shale, 5 Limestone, 7 Halite, 10 Coal)"],
        legend=["Interpreted", "Predicted"],
        height=320,
        key="column",
    )
    pl.caption("Class numbers follow the order " + ", ".join(f"{k} {name}" for k, name in enumerate(CLASS_NAMES)) + ". An interpreted value of -1 marks a depth without interpretation.")
    left, right = pl.columns(2)
    with left:
        pl.subheader("Confidence")
        pl.line_chart(run, x=2, y=[4], where=(0, "depth"), labels=["Measured depth (m)", "Top probability"], height=220, key="confidence")
    with right:
        pl.subheader("Gamma ray")
        pl.line_chart(run, x=2, y=[6], where=(0, "depth"), labels=["Measured depth (m)", "GR (API)"], height=220, key="gamma")
    pl.subheader("Lithologies")
    pl.bar_chart(run, x=1, y=[2, 4], where=(0, "class"), labels=["Lithology", "Share of depths (%)"])
    pl.feed(
        run,
        fields=[1, 3, 5, 6],
        labels=["Lithology", "Predicted depths", "Interpreted depths", "Recall"],
        where=(0, "class"),
        height=260,
        key="classes",
        empty="The lithologies appear after the run.",
    )
    if run.state == "done" and rows_of(run, "depth"):
        pl.download("Download the predictions", lambda: predictions_csv(run), filename="lithology.csv", mime="text/csv", key="csv")

with about_tab:
    pl.markdown(
        "The scores below come from the 10 hidden-test wells of FORCE 2020, 122,397 depths that played no part in the "
        "training or the choice of settings. The penalty is the negative mean of the competition penalty matrix, so 0 is "
        "perfect and more negative scores are worse."
    )
    pl.table(
        [
            {"Model": "LightGBM, published by the original project", "Penalty": "-0.5782", "Accuracy": "77.2 %", "Macro F1": "0.493"},
            {"Model": "LightGBM, reproduced (seed 42, bundled)", "Penalty": "-0.5782", "Accuracy": "77.2 %", "Macro F1": "0.493"},
            {"Model": "LightGBM, seeds 1, 2 and 3", "Penalty": "-0.566 to -0.581", "Accuracy": "77.2 to 77.9 %", "Macro F1": "0.478 to 0.495"},
            {"Model": "Logistic regression benchmark", "Penalty": "-0.6403", "Accuracy": "75.9 %", "Macro F1": "0.459"},
            {"Model": "Always shale benchmark", "Penalty": "-1.3080", "Accuracy": "58.7 %", "Macro F1": "0.067"},
        ]
    )
    pl.markdown(
        "The model is strong on shale, sandstone, limestone, chalk, halite and coal, and weak on the mixed class "
        "sandstone/shale, on marl, tuff and dolomite. It scores behind twelve of the thirteen finalists of the 2020 "
        "competition, whose hidden-test penalties ranged from -0.469 to -0.944. The confidence is not calibrated."
    )
    pl.markdown(
        "Data from Bormann et al. (2020), *FORCE 2020 Well well log and lithofacies dataset for machine learning competition*, "
        "[DOI 10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156), under "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode), provided as is without warranties. "
        "Contains data under the Norwegian licence for Open Government data "
        "([NLOD 2.0](https://data.norge.no/nlod/en/2.0)) distributed by the Norwegian government. "
        "The bundled sample is an extract made for this workflow: five wells, with their depth, 13 log curves and "
        "interpreted lithology only. Neither the dataset's authors nor the Norwegian government endorse this workflow. "
        "Model and code by Wisnu Anugrah Pratama under the MIT licence."
    )
