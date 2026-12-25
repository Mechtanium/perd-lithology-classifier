# Lithology classifier

This [PERD](https://perd.app) workflow predicts the rock type at all depths of a well from its wireline logs. It adapts the [ZC2026 Well-Log Lithology Classifier](https://github.com/wapratama/ZC2026-well-log-litho-classifier) of Wisnu Anugrah Pratama, a project of the DataTalks.Club Machine Learning Zoomcamp. The original README is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md), and the original package, notebook, scripts and tests keep their folders.

## Method

A LightGBM gradient-boosting model classifies twelve lithologies, from sandstone and shale to halite, anhydrite, coal and basement. Its 35 features come from the logs of one well at a time. They are the raw curves, the logarithms of the resistivities and the rate of penetration, the density porosity, the neutron-density separation, the gamma ray scaled by the well's own 5th and 95th percentiles, gradients, rolling means and standard deviations over about 2.3 m and 9.3 m, and the measured depth. Missing curves stay missing, because LightGBM handles gaps natively.

The original notebook chose the features and the hyperparameters by five-fold cross-validation grouped by well on the 98 training wells. The bundled model is the notebook's final model, trained on every fifth sample of those wells. Errors are scored with the penalty matrix of the FORCE 2020 competition, where the score is the negative mean penalty $S$

$$S = -\frac{1}{N}\sum_{i=1}^{N} A_{y_i \hat{y}_i}$$

where:

- $N$ is the number of depths
- $y_i$ and $\hat{y}_i$ are the interpreted and the predicted class at depth $i$
- $A$ is the $12 \times 12$ penalty matrix, with zeros on the diagonal and up to 4 for very different rocks

A score of 0 is perfect, and more negative scores are worse.

## Operations

| Operation | Purpose | Answers |
| --- | --- | --- |
| `classify` | Predicts the lithology of a log table and scores it against an always-shale benchmark | A stream of progress, scores, class shares and one row per depth |
| `predict_table` | Predicts the lithology of a log table | CSV text with the class, the FORCE code, the confidence and optionally all probabilities |
| `train` | Trains a new model with validation by well | A stream of test scores per round, the final scores, a majority-class benchmark and the model text |
| `example_logs` | Returns a bundled sample | CSV text |

The page runs `classify` and `train`, charts the lithology column, the confidence and the class shares, and exports the predictions and the trained model.

## Input data

The workflow opens with the bundled hidden-test well 16/2-7, which the model never saw. Other wells need a table with the columns below.

| Column | Content |
| --- | --- |
| `WELL` | Name of the well, optional for a single well |
| `DEPTH_MD` | Measured depth in metres, at about 0.152 m spacing |
| `GR`, `RHOB`, `NPHI`, `DTC`, `RDEP`, `RMED`, `RSHA`, `PEF`, `CALI`, `BS`, `SP`, `DRHO`, `ROP` | Log curves, any of which may be missing, with null values such as -999.25 allowed |
| `FORCE_2020_LITHOFACIES_LITHOLOGY` | Interpreted lithology as a FORCE code or a name, optional for prediction and required for training |

The features need at least 15 consecutive samples per well, and 61 or more work better. Logs at another spacing should be resampled to about 0.152 m first.

## A file of your own

On the page, choose **My file** and press **Log table**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"WELL": "16/2-7", "DEPTH_MD": 704.1, "GR": 55.2, "RHOB": 2.31}, ...]`. `python tools/to_json.py logs.csv` turns a CSV file with commas, semicolons or tabs into one. In a call from Python, pass a connected file as `data`, or CSV text as `logs`.

## Accuracy

The scores come from the 10 hidden-test wells of FORCE 2020, 122,397 depths that played no part in the training or the choice of settings.

| Model | Penalty | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| LightGBM, published by the original project | -0.5782 | 77.2 % | 0.493 |
| LightGBM, reproduced here with seed 42 (bundled) | -0.5782 | 77.2 % | 0.493 |
| LightGBM, seeds 1, 2 and 3 | -0.566 to -0.581 | 77.2 to 77.9 % | 0.478 to 0.495 |
| Logistic regression benchmark | -0.6403 | 75.9 % | 0.459 |
| Always shale benchmark | -1.3080 | 58.7 % | 0.067 |

The model beats both benchmarks. On the 10 leaderboard wells it scores -0.5459 against -1.1641 for always shale. It is strong on shale, sandstone, limestone, chalk, halite and coal, and weak on the mixed class sandstone/shale, on marl, tuff and dolomite. The thirteen finalists of the 2020 competition scored between -0.469 and -0.944 on the hidden wells, and this model ranks behind twelve of them. The confidence is the top probability of the model and is not calibrated. All wells come from the Norwegian North Sea, so results elsewhere are untested.

The default training of the page uses only four bundled wells and scores about -0.83 on well 16/2-7, against -0.61 for the bundled model. Training on many wells matters.

To rebuild the bundled model and repeat the check, place `train.csv`, `hidden_test.csv`, `leaderboard_test_features.csv` and `leaderboard_test_target.csv` from the competition repository in a folder and run `python lithology_classifier.py rebuild --data FOLDER`. It takes about three minutes on four cores.

## Data and licence

The code of the original project is under the MIT licence, copyright 2026 Wisnu Anugrah Pratama, in [LICENSE](LICENSE).

The data come from Bormann et al. (2020), *FORCE 2020 Well well log and lithofacies dataset for machine learning competition*, Zenodo, [DOI 10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156), published under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) through the [competition repository](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition). The licence provides the data as is, without warranties. Contains data under the Norwegian licence for Open Government data ([NLOD 2.0](https://data.norge.no/nlod/en/2.0)) distributed by the Norwegian government, which the dataset names as the source of the original well logs.

The workflow bundles an extract of these data in `bundled/`, changed from the original files for this workflow: it keeps only the hidden-test well 16/2-7 and the training wells 16/2-6, 16/4-1, 16/8-1 and 16/11-1 ST3, and only their depth, the 13 log curves and the interpreted lithology, saved as compressed CSV. It also bundles the trained model and the penalty matrix of the competition. The full data set of about 300 MB is not included. Neither the authors of the dataset nor the Norwegian government endorse this workflow.
