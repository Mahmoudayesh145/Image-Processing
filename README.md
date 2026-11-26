# Traffic Sign Recognition Pipeline (`placebo`)

Course Project for **Computer Engineering — Image Processing Course** (Cairo University).

This repository implements the **`placebo` v2 Super-Model** for classical traffic sign recognition, synthesizing the strongest verified techniques across all project branches (`main`, `momo` 12-stage, `PLAN.md`, `origin/Ayesh` Model 3, and `origin/hema`) strictly using **classical image processing** and **classical machine learning** (zero deep learning or pretrained networks) and full compatibility with Python 3.13 & OpenCV 5.0 (no deprecated `cv2.HOGDescriptor`).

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

## Placebo v2 Architecture (`src/`)
1. **Sanitization (`src/sanitize.py`)**: Safe decoding of BGR, grayscale, BGRA, and 16-bit PNGs to 3-channel uint8 BGR.
2. **Quality Metrics (`src/quality.py`)**: Extracts raw HSV `mean_v`, `mean_s`, contrast spread (`P95 - P5`), log Laplacian variance, and log native size; calibrates CLAHE thresholds strictly from training quantiles.
3. **Preprocessing & Surgical Cleaning (`src/preprocess.py`)**:
   - **Strict Surgical Telea Inpainting**: Removes artificial vivid green foliage and neon magenta graffiti patches (`S >= 110`, `0%` false-trigger rate on clean images).
   - **Selective Neutral-Pixel White Balance**: Corrects strong color casts while protecting blue Class 4 signs.
   - **Canonical Resize & Lab Normalization**: `64×64` resize (`INTER_AREA`/`INTER_LINEAR`), Lab `L`-channel `[2, 98]` percentile stretch, gated adaptive gamma, and quality-gated CLAHE.
4. **Multi-Branch & Complementary Features (`src/features.py`)**:
   - Primary (`2,893` dims): `A` Global HOG (`1764`), `A2` Inner-ROI HOG (`324`), `C` `6×6` Lab/HSV grid (`108`), `D` concentric geometric cues (`13`), `E` raw quality (`5`), `G` cast-robust asymmetry & triangle-vs-circle contour cues (`31`), `H` Lab chromaticity HOG (`648`).
   - Complementary (`M_ce` + `M_dt`): Concentric Hellinger HSV/LAB histograms + 3-scale `3×3` Canny edge grid + Hu moments (`153` dims), plus inner `8×8` zoning & `'0'` loop / `'2'-vs-'3'` hole topology (`144` dims).
   - Specialists: `F2` (`4,974` + `M_dt`) for `0-vs-1` and `F12` (`4,284` + `M_ce`) for `1-vs-2`.
5. **Diverse Ensemble, OOF Meta-Stacker & Cascade (`src/cascade.py`, `src/augment.py`)**:
   - **Proportional Multi-Defect Augmentation**: `1/3` uniform augmentation across all classes covering occlusion, foliage, graffiti, perspective, blur, dark, glare, and color cast.
   - **Primary 5-Class Ensemble**: Raw RBF-SVM (`C=10`) + Hellinger signed-sqrt RBF-SVM (`C=10`) + Hellinger Poly-2 SVM (`C=5`) + LogisticRegression + Rich Semantic HistGBM (fed with `C, D, E, G, M_ce, M_dt`, Shrinkage-LDA posteriors, and class-prototype cosine similarities).
   - **Multi-Kernel Specialists**: `0-vs-1` (`F2` raw RBF + Hellinger `F2+M_dt` RBF + Poly-2) and `1-vs-2` (Hellinger `F12+M_ce` RBF + Poly-2 + Semantic HGB).
   - **Hybrid Stack-Cascade & Confidence-Gated TTA-B**: Blends a 3-fold group-OOF `LogisticRegression` meta-stacker (`0.55`) with the weighted ensemble (`0.45`), routes through `0-vs-1` (`α=0.85`) and `1-vs-2` (`β=0.65`), and triggers deterministic `92% crop + unsharp + ±1px shift` TTA only on low-confidence/borderline samples.
   - **Compact `float16` Storage**: Strips unused `LDA.covariance_` and quantizes SVM support vectors to `float16` (< 25 MB per artifact, `~4.87e-7` max prob difference).

---

## Verified Benchmark Results (Leak-Free Track-Grouped Evaluation)

All branch pipelines were evaluated on the exact same frozen `StratifiedGroupKFold` track-grouped splits (`evaluation_harness/dataset_splits.csv`): 5-fold CV (`5,790` images) and an untouched Locked Test Split (`1,170` images, `39` unseen physical tracks).

| Pipeline | 5-Fold CV WF1 (`N=5,790`) | CV Macro F1 | CV Errors | Fold-0 9-Regime Stress Avg | Locked Test WF1 (`N=1,170`) | Locked Macro F1 | Test Errors |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `origin/Ayesh` (Model 3) | 97.07% ± 0.67% | 94.63% | 173 | 90.80% | 97.74% | 95.71% | 27 |
| `momo` (12-stage) | 97.41% ± 0.48% | 95.55% | 149 | — | 99.06% | — | 11 |
| `PLAN.md` pipeline | 97.44% ± 0.66% | 95.82% | 147 | — | 99.14% | — | 10 |
| `origin/hema` (80/20 leak-free) | 97.77% | 94.92% | 128 | 93.84% | 98.98% | 98.09% | 12 |
| `origin/hema` (5-fold leak-free) | 97.83% ± 0.27% | 95.95% | 127 | 92.98% | 99.40% | 98.33% | 7 |
| `Placebo` v1 | 98.47% ± 0.30% | 96.81% | 88 | 95.34% | 99.57% | — | 5 |
| **`Placebo` v2 (this branch)** | **98.58% ± 0.42%** | **96.78%** | **81** | **95.98%** | **99.57%** | **98.72%** | **5** |

---

## Repository Structure & Commands
```text
.
├── .gitignore
├── README.md
├── requirements.txt        # Exact pinned Python 3.13 dependencies
├── predict.py              # Autograder CLI entry point (--input-dir, --output-csv)
├── models/                 # Pre-trained xz-compressed models (< 25 MB each) for offline inference
│   ├── pipeline_config.joblib
│   ├── primary_svm_raw.joblib
│   ├── primary_svm_hl.joblib
│   ├── primary_poly_hl.joblib
│   ├── specialist_01.joblib
│   └── specialist_12.joblib
├── src/
│   ├── __init__.py
│   ├── config.py           # Hyperparameters, weights, and thresholds
│   ├── sanitize.py         # Safe .png ingestion and channel sanitization
│   ├── quality.py          # Raw quality metrics & threshold calibration
│   ├── preprocess.py       # Surgical Telea inpainting, white balance, resize, Lab normalization, TTA views
│   ├── features.py         # Multi-branch features (A..H, M_ce, M_dt, F2, F12) & Hellinger/prototype transforms
│   ├── augment.py          # Proportional multi-defect training augmentation & 9-regime stress simulation
│   ├── cascade.py          # Float16 model loading, Hybrid stacker + cascade routing, confidence-gated TTA-B
│   ├── train.py            # Reproducible training & 3-fold group-OOF stacker fitting
│   └── evaluate.py         # Real-defect breakdown & 9-regime stress evaluation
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
