# Traffic Sign Recognition Pipeline (`placebo`)

Course Project for **Computer Engineering — Image Processing Course** (Cairo University).

This repository implements an end-to-end traffic sign recognition pipeline strictly using **classical image processing** and **classical machine learning** techniques (no deep learning or pretrained neural networks).

---

## Team Information
- **Team Number:** [Fill in Team Number]
- **Members:**
  - Name: `[Member 1 Name]`, ID: `[Member 1 ID]`
  - Name: `[Member 2 Name]`, ID: `[Member 2 ID]`
  - Name: `[Member 3 Name]`, ID: `[Member 3 ID]`
  - Name: `[Member 4 Name]`, ID: `[Member 4 ID]`

---

## Shared Team Resources
- **TA Questions Tracking Sheet:** [Google Docs Link](https://docs.google.com/document/d/1ztj39tRImpzQm5oMJlDHQVvqAJGbsg44AIJqaILWyEY/edit?usp=sharing)

---

## Target Classes
| Label | Class Name | Shape & Color Signature |
|:---:|:---|:---|
| **0** | Speed Limit 20 | Circular, Red border, White interior, Digits "20" |
| **1** | Speed Limit 30 | Circular, Red border, White interior, Digits "30" |
| **2** | No Heavy Trucks | Circular, Red border, White interior, Red truck (left) + black car (right) |
| **3** | Priority at Intersection | Triangular (upward), Red border, White interior, Black cross |
| **4** | Go Straight | Circular, Solid Blue background, White upward arrow |

---

## Submission & Execution Contract
The autograder runs:
```bash
python predict.py --input-dir <path to test images> --output-csv predictions.csv
```

- **Environment:** Python 3.13 (CPU only, non-root user, completely offline).
- **Input Filtering:** Only files ending in `.png` are processed (sorted by file name); other files are ignored.
- **Output Format:** CSV with header `file_name,class` and integer labels `0..4`.
- **Zero-Crash & Determinism:** Each image decode/inference is wrapped in `try/except` with majority-class fallback (`1`), and repeated runs produce identical CSV outputs.

---

## Pipeline Architecture (`src/`)
1. **Sanitization (`src/sanitize.py`)**: Safe decoding of BGR, grayscale, BGRA, and 16-bit PNGs to 3-channel uint8 BGR.
2. **Quality Metrics (`src/quality.py`)**: Extracts raw HSV `mean_v`, `mean_s`, contrast spread (`P95 - P5`), log Laplacian variance, and log native size; calibrates CLAHE gating strictly from training quantiles.
3. **Preprocessing (`src/preprocess.py`)**:
   - Selective neutral-pixel white balance (corrects color casts while protecting blue Class 4 signs).
   - Canonical `64×64` resize (`INTER_AREA` downscale / `INTER_LINEAR` upscale).
   - Lab `L`-channel normalization: `[2, 98]` percentile stretch → gated adaptive gamma → quality-gated CLAHE (`clipLimit=3.0`, `4×4`).
4. **Multi-Branch Features (`src/features.py`)**:
   - `A` (1,764): Global HOG on normalized luminance.
   - `A2` (324): Inner-ROI HOG (`60%` central crop).
   - `C` (108): `6×6` soft spatial grid of Lab `a*`, `b*`, and HSV `S`.
   - `D` (13): Concentric geometric zones (inner disc, outer ring, corners).
   - `E` (5): Standardized Stage-2 quality vector.
   - `G` (31): Cast-robust color-excess, left/right inner-disk red/dark asymmetry, and triangle-vs-circle contour cues.
   - `H` (648): Chromaticity HOG on Lab `a*` and `b*`.
   - `F2` (4,974): High-res `0-vs-1` specialist features (fine digit HOG + Otsu/adaptive binary topology).
   - `F12` (4,284): Fine `1-vs-2` specialist features (inner Lab `a*` & normalized-`L` 4×4 HOG + horizontal red/luminance asymmetry).
5. **3-Stage Cascade (`src/cascade.py`)**:
   - **Primary 5-class ensemble**: `0.70 * RBF-SVM (C=10)` + `0.15 * LogisticRegression (C=0.2)` + `0.15 * Semantic HistGBM` (`C+D+E+G`).
   - **Specialist `0-vs-1`**: L2-normalized RBF-SVM (`C=0.5, class_weight="balanced"`) blended at `α = 0.85` when primary top prediction is `0` or `1`.
   - **Specialist `1-vs-2`**: L2-normalized RBF-SVM (`C=3.0`) blended at `β = 0.65` when prediction after Stage 2A is `1` or `2`.

---

## Verified Benchmark Results (Track-Grouped Evaluation)

| Pipeline | 5-Fold CV Weighted F1 (N=5,790) | 5-Fold Macro F1 | CV Errors | Locked Test Weighted F1 (N=1,170) | Locked Test Errors |
|:---|:---:|:---:|:---:|:---:|:---:|
| 12-stage baseline | 97.41% ± 0.48% | 95.55% | 149 | 99.06% | 11 |
| `PLAN.md` pipeline | 97.44% ± 0.66% | 95.82% | 147 | 99.14% | 10 |
| **Placebo (this branch)** | **98.47% ± 0.30%** | **96.71%** | **88** | **99.57%** | **5** |

---

## Repository Structure & Commands
```text
.
├── .gitignore
├── README.md
├── requirements.txt        # Exact pinned Python 3.13 dependencies
├── predict.py              # Autograder CLI entry point (--input-dir, --output-csv)
├── models/                 # Pre-trained xz-compressed models committed for offline inference
│   ├── pipeline_config.joblib
│   ├── primary_model.joblib
│   ├── specialist_01.joblib
│   └── specialist_12.joblib
├── src/
│   ├── __init__.py
│   ├── config.py           # All hyperparameters and weights in one place
│   ├── sanitize.py         # Stage 1 bulletproof .png loading
│   ├── quality.py          # Stage 2 quality metrics & threshold calibration
│   ├── preprocess.py       # Color balance, resize, Lab luminance normalization
│   ├── features.py         # Primary branches (A, A2, C, D, E, G, H) & specialists (F2, F12)
│   ├── cascade.py          # Ensemble + 0-vs-1 & 1-vs-2 cascade inference
│   ├── train.py            # Reproduces splits, CV/test eval, and trains final models/
│   └── evaluate.py         # Per-defect breakdown and synthetic stress tests
├── tests/
│   └── test_pipeline.py    # Unit & end-to-end CLI/determinism tests
└── EDA/                    # Exploratory data analysis script and figures
```

### Retrain from Scratch (e.g., for the 2-hour extension)
```bash
python -m src.train --data-dir "Training Set" --eval-cv --eval-test
```

### Run Unit & CLI Tests
```bash
python -m pytest -v tests/
```
