# Pluto — Traffic Sign Image Classifier

## Submission files

- `model.joblib` — main classifier and digit specialist.
- `predict.py` — image prediction script.
- `src/` — preprocessing and feature extraction required by the model.
- `requirements.txt` — runtime dependencies.M

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Put the PNG images in a folder, then run:

```bash
python predict.py --input-dir path/to/images --output-csv predictions.csv
```

The output CSV has the columns `file_name,class` and one row for each PNG
in the input folder. Labels are integers from 0 to 6 (original 5 classes plus
5: Stop and 6: Uneven Road). If an image cannot be
read or processed, the predictor assigns fallback label 1 and continues.

The two classifiers are stored in one `model.joblib` file. The predictor
also needs the Python modules in `src/`; the model file alone is not runnable.
