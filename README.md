# Pluto Phase 2 — 7-Class Traffic Sign Image Classifier

## Submission files

- `model.joblib` — 7-class main classifier, `0-vs-1` digit specialist, and `3-vs-6` triangle-interior specialist.
- `predict.py` — standalone CLI image prediction script.
- `train.py` — reproducible 5-fold GroupKFold CV and final training script.
- `src/` — preprocessing, augmentation, quality gating, and classical feature extraction required by the model.
- `requirements.txt` — runtime dependencies.

## Run inference

Install dependencies:

```bash
pip install -r requirements.txt
```

Put PNG images in a folder, then run:

```bash
python predict.py --input-dir path/to/images --output-csv predictions.csv
```

The output CSV has columns `file_name,class` and one row per `.png` file in `--input-dir`. Labels are integers `0..6`:

- `0`: Speed Limit 20
- `1`: Speed Limit 30
- `2`: No Heavy Trucks
- `3`: Priority at Intersection
- `4`: Go Straight
- `5`: Stop
- `6`: Uneven Road

If an image cannot be read or processed, `predict.py` assigns fallback label `1` and continues.

## Phase 2 changes

- Extended `src/config.py`, `src/augment.py`, `train.py`, and `predict.py` to support all 7 classes (`0..6`), adding `5: Stop` (asymmetric) and `6: Uneven Road` (horizontally symmetric) with balanced dual-regime mild/stress/targeted augmentation.
- Added `T_tri36` (`extract_tri36_features` in `src/features.py`, wired via `src/lean_features.py`), reusing Views B/C/P4 to extract triangle-interior luminance HOGs, directional Sobel gradients, center-stem vs lower-band dark-ink projections, and double-hump cues.
- Added `specialist_36` (mirroring the `0-vs-1` specialist) gated exclusively on `{3, 6}` predictions so classes `0, 1, 2, 4, 5` are never altered by the 3-vs-6 refinement.
