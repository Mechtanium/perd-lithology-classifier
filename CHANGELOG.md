# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Log table**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `classify`, `predict_table` and `train` accept the file as the new optional parameter `data` and read it from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.1

- The data credits on the page and in the README now link the CC BY 4.0 and NLOD 2.0 licences, use the NLOD attribution line and say that the bundled sample is an extract of the original files.

## 0.1.0

- First version as a PERD workflow, ported from the ZC2026 Well-Log Lithology Classifier of Wisnu Anugrah Pratama.
- The model of the original notebook ships as LightGBM text in `bundled/`, because pickle and joblib files can run code on loading. It reproduces the published hidden-test penalty of -0.5782.
- The operations `classify`, `predict_table`, `train` and `example_logs` replace the FastAPI service, which stays in `predict.py`.
- An always-shale benchmark stands beside the scores of the model, and a majority-class benchmark beside a new training.
- A small sample of the FORCE 2020 data comes with the workflow, so a first run needs no upload.
