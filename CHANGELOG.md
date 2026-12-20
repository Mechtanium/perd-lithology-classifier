# Changelog

## 0.1.0

- First version as a PERD workflow, ported from the ZC2026 Well-Log Lithology Classifier of Wisnu Anugrah Pratama.
- The model of the original notebook ships as LightGBM text in `bundled/`, because pickle and joblib files can run code on loading. It reproduces the published hidden-test penalty of -0.5782.
- The operations `classify`, `predict_table`, `train` and `example_logs` replace the FastAPI service, which stays in `predict.py`.
- An always-shale benchmark stands beside the scores of the model, and a majority-class benchmark beside a new training.
- A small sample of the FORCE 2020 data comes with the workflow, so a first run needs no upload.
