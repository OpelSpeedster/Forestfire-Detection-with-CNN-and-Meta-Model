# FireCascade AI — repository facts and evaluation

This supplemental document leaves the existing README intact and distinguishes the checked-in evaluation artifact from results reproducible using the current checkout.

## Current implementation

FireCascade provides a browser dashboard and Python server for video/image analysis. Its stages are implemented in `firecascade/`: video sampling, the FireNet three-class classifier, Grad-CAM, optional SAM segmentation, temporal escalation, optional Muse Spark review, Telegram delivery, and SQLite storage. The classifier is the only stage that assigns fire/smoke/normal classes; segmentation and the language model are not classifiers and do not override it.

The checked-in tree does not include the FireNet weights at the default path `models/firenet_mobilenetv2.h5`, nor the Kaggle train/validation/test data. Unless weights are supplied through the configured path, the classifier uses a clearly labeled heuristic fallback. Fallback confidence values are not machine-learning evaluation metrics.

Run the standard-library smoke checks and synthetic demo:

```bash
python tests/smoke_test.py
python scripts/demo.py
python server.py
```

Install optional packages from `requirements.txt` for vision features. Configure `MODEL_API_KEY` and Telegram credentials only if live integrations are intended; without credentials the relevant features use disabled/dry-run behavior.

## Evaluation

`firecascade/evaluation.py` calculates accuracy and per-class precision, recall, F1, support, and confusion matrix from labeled predictions. `scripts/evaluate.py` runs the real classifier on the test directory and writes `data/eval_results.json`; it refuses to evaluate when the real model weights are unavailable. To run it, provide the dataset at `data/forestfire-classifier-dataset/{train,val,test}/{fire,nofire,smoke}/`, train or supply weights, and then run:

```bash
python scripts/train.py
python scripts/evaluate.py
```

The repository currently contains a stored `data/eval_results.json` report for **406** images: accuracy **0.8103**; fire support 122, smoke support 138, and normal support 146. This is a historical artifact in the repository. Because neither its test images nor the evaluated weights are included, this checkout cannot independently reproduce or verify the stored result. It must not be presented as the performance of the default heuristic fallback.

The 13 standard-library smoke tests include checks that empty evaluation inputs are reported as unevaluated and that sample confusion-matrix arithmetic is correct. Those tests validate the metric code and pipeline contracts, not FireNet's predictive quality.
