# Traffic Sign Classifier Submission

This folder contains the fitted model and the inference code required to classify PNG images.

## Run

Install the dependencies, then run:

```bash
python -m pip install -r requirements.txt
python predict.py --input-dir path/to/images --output-csv predictions.csv
```

The input folder is scanned for `.png` files (not recursively). The output CSV has the columns `file_name,class` and contains one row per PNG, with class labels from 0 to 4.

## Files

- `model.joblib` — fitted scaler, feature weights, PCA projection, and SVC classifier.
- `predict.py` — command-line prediction script.
- `src/` — preprocessing and feature extraction modules required by the model.
- `requirements.txt` — inference dependencies.

The model bundle uses Python pickle/joblib serialization. Install the listed dependency versions and load this file only from a trusted source.
