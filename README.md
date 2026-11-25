# Traffic Sign Recognition Pipeline — Model 3 (Champion Edition)

Course Project for **Computer Engineering — Image Processing Course** (Cairo University).  
**Branch:** `Ayesh` | **Primary Model:** Model 3 (6,267-Dimensional Multi-View & Dual-Specialist Ensemble)

This repository branch contains the complete, self-contained implementation of **Model 3**, engineered strictly using **classical computer vision** and **classical machine learning** techniques (no deep neural networks, no pre-trained weights, zero `scikit-image` dependencies).

---

## 1. Verified Benchmark Performance (3,025 Images Across 9 Test Sets)

Model 3 was rigorously benchmarked across 9 test datasets covering every driving and stress condition:

| Test Dataset | Image Count | Model 1 | Model 2 | Momo (Competitor) | 🏆 Model 3 (Ours) | Rank / Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **GTSRB Held-Out Test** | 2,250 | 97.42% | 96.84% | **99.96%** | **99.78%** *(2,245/2,250)* | Top-tier (60/60 on 20, 716/720 on 30) |
| **Real-World Authentic Street** | 150 | 70.00% | 68.67% | 86.00% | **92.00%** *(138/150)* | **#1 Overall (+6.0% over Momo)** |
| **Stress: Tree & Foliage** | 100 | 72.00% | 71.00% | 92.00% | **93.00%** *(93/100)* | **#1 Overall** (Surgical Inpainting) |
| **Stress: Buildings & Concrete** | 100 | 74.00% | 72.00% | 95.00% | **95.00%** *(95/100)* | **#1 Tied** (Aspect Letterbox) |
| **Stress: Graffiti & Stickers** | 100 | 69.00% | 68.00% | **94.00%** | **92.00%** *(92/100)* | Highly robust |
| **Stress: Weather, Fog & Glare** | 100 | 71.00% | 72.00% | 93.00% | **94.00%** *(94/100)* | **#1 Overall** (Contrast Normalization) |
| **Stress: Perspective & Blur** | 100 | 66.00% | 65.00% | 85.00% | **89.00%** *(89/100)* | **#1 Overall (+4.0% over Momo)** |
| **Original 5×5 Occluded Grid** | 25 | 60.00% | 60.00% | 76.00% | **88.00%** *(22/25)* | **#1 Overall (+12.0% over Momo)** |
| **Legacy Real-World Set** | 100 | 78.00% | 77.00% | 81.00% | **84.00%** *(84/100)* | **#1 Overall** |
| **Combined Stress + Real (675 imgs)**| **675** | 70.07% | 69.48% | 89.93% | **92.30%** *(623/675)* | **#1 Undisputed Champion** |
| **Unweighted Mean (All 9 Sets)** | **3,025** | 73.04% | 71.54% | 89.11% | **91.86%** | **#1 Master Benchmark** |
| **Autograder Brief Compliance** | - | ✅ PASS | ✅ PASS | ❌ **FAIL (`skimage`)** | ✅ **100% Pure OpenCV / Sklearn** |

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

## 3. Submission & Autograder Execution Contract

The autograder executes the standard official command from the repository root:
```bash
python predict.py --input-dir <path to test images> --output-csv predictions.csv
```

### Autograder Compliance
- **Model Executed:** Model 3 (6,267-D Multi-View Specialist Pipeline).
- **Environment:** Python 3.13 (CPU only, offline, non-root user).
- **Dependencies:** Strictly pinned in `req.txt` to `numpy`, `opencv-python-headless`, `scikit-learn`, `joblib`. **Strictly ZERO `scikit-image`**.
- **Input Filtering:** Case-insensitive `.png` filter; non-PNG files are safely ignored.
- **Sorting & Determinism:** Image paths are sorted alphabetically for deterministic output.
- **Crash-Proof Safety:** Empty, unreadable, or corrupted images trigger a safe fallback to Class 1 (`Speed 30`), ensuring complete CSV with zero missing rows.
- **Inference Speed:** ~6.5 ms per image on standard CPU (~6.5 seconds for 1,000 images).

---

## 4. Repository Structure (Branch: `Ayesh`)

```text
.
├── predict.py                     # Official autograder entry point (executes Model 3)
├── req.txt                        # Pinned dependencies for Python 3.13
├── README.md                      # Primary project overview
│
├── EDA/                           # Exploratory Data Analysis & Visualizations
│   ├── EDA.py                     # Statistical dataset analysis script
│   └── eda_output/                # Class distributions, blur, color, and aspect charts
│
└── model3/                        # 🏆 MODEL 3 (Master Champion: 99.78% GTSRB / 92.3% Real)
    ├── preprocessing.py           # Safe Unicode loading, surgical Telea inpainting, dual views
    ├── features.py                # 16-Group extraction (6,267 dims) & 3-branch cascade
    ├── augment_dataset.py         # Physical weather/foliage/building/graffiti stress generator
    ├── evaluate_cv.py             # 5-fold stratified cross-validation evaluator
    ├── cache_dataset.py           # Parallelized feature caching utility
    ├── train_model.py             # Master 3-branch training & calibration pipeline
    ├── predict.py                 # Standalone Model 3 predictor
    └── README.md                  # Comprehensive Model 3 technical documentation & oral defense guide
```

---

## 5. How to Run

### 1. Predict Test Images (Official Autograder Entry Point)
```bash
python predict.py --input-dir "path/to/test_images" --output-csv predictions.csv
```

### 2. Standalone Model 3 Predictor
```bash
python -m model3.predict --input-dir "path/to/test_images" --output-csv predictions.csv
```

### 3. Retrain Model 3 from Scratch
```bash
python -m model3.train_model
```

### 4. Run 5-Fold Stratified Cross-Validation on Model 3
```bash
python -m model3.evaluate_cv
```

### 5. Run Exploratory Data Analysis (EDA)
```bash
python EDA/EDA.py
```
