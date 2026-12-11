# Athena Lite — Fast Classical Traffic Sign Recognition

100% Classical Computer Vision & Classical Machine Learning pipeline (zero deep learning, zero neural networks, CPU-only, offline, deterministic).

## Repository Layout
- `predict.py` — Autograder CLI entry point (`--input-dir`, `--output-csv`, `.png`-only, `file_name,class` header).
- `requirements.txt` — Python dependencies (`numpy`, `opencv-python-headless`, `scikit-learn`, `scikit-image`, `joblib`).
- `models/` — Two LZMA-compressed classical model artifacts (<99 MB each, `105.19 MB` total):
  - `athena_lite_base.joblib` (`56.52 MB`) — Pillar 3 (`ExtraTrees` + `HistGB`) & Pillar 4 (`LR` + `Calibrated LinearSVC` + `ExtraTrees` + `HistGB`).
  - `athena_lite_spec.joblib` (`48.67 MB`) — Stage-2 pairwise specialists (`Spec42`, `Spec12`, and upgraded `Spec01` with `sp01_hard_hgb`).
- `src/` — Classical preprocessing, feature extraction, and ensemble inference modules.

## Usage
```bash
pip install -r requirements.txt
python predict.py --input-dir <path_to_pngs> --output-csv predictions.csv
```
