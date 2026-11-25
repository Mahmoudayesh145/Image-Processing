# Traffic Sign Recognition Pipeline

Course Project for **Computer Engineering — Image Processing Course** (Cairo University).

This repository contains an end-to-end classification pipeline for traffic sign recognition built strictly using **classical image processing** and **classical machine learning** techniques (no deep neural networks, no pre-trained weights, no external datasets).

---

## 1. Team Information
- **Team Number:** [Fill in Team Number]
- **Members:**
  - Name: `[Member 1 Name]`, ID: `[Member 1 ID]`
  - Name: `[Member 2 Name]`, ID: `[Member 2 ID]`
  - Name: `[Member 3 Name]`, ID: `[Member 3 ID]`
  - Name: `[Member 4 Name]`, ID: `[Member 4 ID]`

---

## 2. Target Classes
| Label | Class Name | Shape & Color Signature |
|:---:|:---|:---|
| **0** | Speed Limit 20 | Circular, Red border, White interior, Digits "20" |
| **1** | Speed Limit 30 | Circular, Red border, White interior, Digits "30" |
| **2** | No Heavy Trucks | Circular, Red border, White interior, Red truck pictogram |
| **3** | Priority at Intersection | Triangular (upward), Red border, White interior, Black cross |
| **4** | Go Straight | Circular, Solid Blue background, White upward arrow |

---

## 3. Verified Performance & Benchmark Results

### Model Overview:
1. **Model 1 (`model1/`):** 98.49% Soft-Voting Ensemble ($2 \times \text{RBF-SVM} + 1 \times \text{Logistic Regression}$) on random train/validation split.
2. **Model 2 (`model2/`):** Champion Leak-Free 5-Fold Stratified Group Cross-Validation Model ($1 \times \text{RBF-SVM} + 1 \times \text{Logistic Regression}$) with Multi-Class Realistic Augmentations (96.42% ± 0.17% mean accuracy across 5 distinct random seeds, 0.9638 Weighted F1, strictly leak-free).
3. **Model 3 (`model3/`):** 🥇 **All-Benchmark Champion (99.78% GTSRB / 92.30% All-Stress & Real-World)**. 6,267-dimensional multi-view representation with surgical Telea inpainting, illumination normalization, 3-branch dual-specialist ensemble, and a Stage-2 binary '20 vs 30' specialist cascade. Pure OpenCV and scikit-learn (zero `skimage`).

| Model | Evaluation Mode | Accuracy | Weighted F1 | Class 0 (Speed 20) Recall | Compliance (No skimage) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Model 1** | Random 80/20 Validation Split | **98.49%** *(1,371 / 1,392)* | **0.9849** | **95.2%** | ✅ 100% Passed |
| **Model 2** | 5-Fold Stratified Group CV (5 Seeds) | **96.42% ± 0.17%** | **0.9638** | **70.8%** | ✅ 100% Passed |
| **Model 3** (Master Champion) | 3,025-Img Multi-Suite Benchmark | **99.78% GTSRB / 92.3% Real** | **0.9978** | **100.0%** | ✅ 100% Passed (Pure cv2/sklearn) |
| **Competitor Momo** | 5-Fold Stratified Group CV (5 Seeds) | 97.85% ± 0.10% | 0.9783 | 82.1% | ❌ **Failed (Used `skimage.feature.hog`)** |

---

## 4. Submission & Execution Contract

The autograder executes the following official command from the repository root:
```bash
python predict.py --input-dir <path to test images> --output-csv predictions.csv
```

### Autograder Compliance
- **Environment:** Python 3.13 (CPU only, non-root user).
- **Network:** Completely offline during evaluation (no network calls).
- **Dependencies:** Strictly pinned to `numpy`, `opencv-python-headless`, `scikit-learn`, `joblib`. **Strictly ZERO `scikit-image`**.
- **Input Filtering:** Case-insensitive `.png` filter; non-PNG files are safely ignored.
- **Sorting & Determinism:** Image paths are sorted alphabetically for deterministic output.
- **Crash-Proof Safety:** Empty, unreadable, or corrupted images trigger a safe fallback to Class 1 (`Speed 30`), ensuring the autograder never crashes and the CSV has zero missing rows.
- **Latency:** ~6.1 ms per image (~6 seconds for 1,000 images).

---

## 5. Repository Structure
```text
.
├── predict.py                     # Official autograder prediction script (supports model1 & model2)
├── model.zip                      # Root archive package containing champion model
├── req.txt                        # Pinned dependencies for Python 3.13
├── README.md                      # Primary project overview
│
├── models/
│   ├── model1.joblib              # Model 1 bundle (98.49% soft-voting ensemble)
│   ├── model2.joblib              # Model 2 bundle (96.42% leak-free CV champion)
│   └── model_student10.joblib     # Primary deployment bundle
│
├── model1/                        # 🥈 MODEL 1 (98.49% Soft-Voting Ensemble)
│   ├── model1.joblib              # Local model artifact
│   ├── preprocessing.py           # Preprocessing pipeline
│   ├── features.py                # 10-Group extraction & GroupScaleTransformer
│   ├── train_model_ensemble.py    # Training script for 98.49% ensemble
│   └── predict.py                 # Standalone Model 1 predictor
│
└── model2/                        # 🥈 MODEL 2 (Leak-Free CV Champion)
    ├── model2.joblib              # Local model artifact
    ├── preprocessing.py           # Letterbox, CLAHE, Bilateral, Unsharp, concentric crops
    ├── features.py                # 10-Group extraction (2,262 dims) & GroupScaleTransformer
    ├── augment_dataset.py         # Multi-class realistic perturbations (blur, glare, gamma)
    ├── evaluate_cv.py             # Leak-free 5-Fold Track Group K-Fold evaluator
    ├── multi_seed_cv.py           # Multi-seed CV benchmark (5 seeds x 5 folds = 25 folds)
    ├── train_model.py             # Full-dataset training script on 9,150 samples
    ├── predict.py                 # Standalone Model 2 predictor
    ├── CLASSIFICATION_REPORT_ALL_MODELS.md # Detailed metrics for all models
    └── MOMO_VS_LAST_VERSION_2_COMPARISON.md # Apples-to-apples comparison vs Momo
│
└── model3/                        # 🥇 MODEL 3 (Master Champion: 99.78% GTSRB / 92.3% Real)
    ├── preprocessing.py           # Surgical Telea inpainting & dual canonical normalization
    ├── features.py                # 16-Group extraction (6,267 dims) & 3-branch cascade
    ├── augment_dataset.py         # Physical weather/foliage/building/graffiti stress generator
    ├── evaluate_cv.py             # 5-fold stratified cross-validation evaluator
    ├── cache_dataset.py           # Parallelized feature caching utility
    ├── train_model.py             # Master 3-branch training & calibration pipeline
    ├── predict.py                 # Standalone Model 3 predictor
    └── README.md                  # Comprehensive Model 3 technical documentation
```

---

## 6. How to Run

### 1. Predict with Default Model (Model 2 Champion)
```bash
python predict.py --input-dir "Test Set" --output-csv predictions.csv
```

### 2. Predict Specifically with Model 3 (Master Champion)
```bash
python -m model3.predict --input-dir "Test Set" --output-csv predictions.csv
```

### 3. Predict Specifically with Model 1 (98.49% Ensemble)
```bash
python model1/predict.py --input-dir "Test Set" --output-csv predictions.csv
```

### 4. Predict Specifically with Model 2
```bash
python model2/predict.py --input-dir "Test Set" --output-csv predictions.csv
```

### 5. Run Leak-Free 5-Fold Cross-Validation on Model 2
```bash
python model2/evaluate_cv.py
```

### 6. Retrain Model 3 from Scratch
```bash
python -m model3.train_model
```
