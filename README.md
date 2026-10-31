# Classical Traffic Sign Recognition Pipeline

Course Project for **Computer Engineering — Image Processing Course** (Cairo University).

This repository contains a deterministic, end-to-end image classification pipeline for traffic sign recognition built strictly using **classical image processing** and **classical machine learning** techniques (zero deep neural networks).

---

## Team Information
- **Members:**
  - Name: `[Member 1 Name]`, ID: `[Member 1 ID]`
  - Name: `[Member 2 Name]`, ID: `[Member 2 ID]`
  - Name: `[Member 3 Name]`, ID: `[Member 3 ID]`
  - Name: `[Member 4 Name]`, ID: `[Member 4 ID]`
---

## 1. Project Overview & Challenges

The objective is to classify 6,960 real-world, imperfect traffic sign images into five classes. 

### Dataset Analysis (EDA Findings)

| Label | Class Name | Count | Dataset Share | Shape & Color Signature | 
| :--- | :--- | :---: | :---: | :--- | 
| **0** | Speed Limit 20 | 210 | $3.02\%$ | Circular, Red border, White interior, Black digits `"20"` | 
| **1** | Speed Limit 30 | 2,220 | $31.90\%$ | Circular, Red border, White interior, Black digits `"30"` | 
| **2** | No Heavy Trucks | 2,010 | $28.88\%$ | Circular, Red border, White interior, Black truck + Red/Orange cargo box | 
| **3** | Priority at Intersection | 1,320 | $18.97\%$ | Triangular (upward), Red border, White interior, Black cross | 
| **4** | Go Straight | 1,200 | $17.24\%$ | Circular, Solid Blue background, White upward arrow | 
| **Total** | **All Classes** | **6,960** | $100.0\%$ | **Imbalance Ratio:** $10.57 : 1$ (Class 1 vs. Class 0) | 

**Key Challenges Handled:**
* **Extreme Class Imbalance:** Class 1 outnumbers Class 0 by a ratio of $10.57 : 1$.
* **The "Hard Pair":** Distinguishing "20" from "30", which only differ by a few pixels on the left digit.
* **Acquisition Defects:** Handling severe glare, deep shadows, and motion blur without losing color fidelity.

---

## 2. Pipeline Summary

Our solution completely avoids deep learning, relying instead on a highly engineered classical pipeline:

1. **Preprocessing & Defect Restoration:**
   * Images are adaptively resized to a canonical $48\times48$ footprint.
   * Lighting defects are neutralized using a damped **Gray-World White Balance** and **CIE LAB CLAHE**.
   * Noise and blur are mitigated via edge-preserving **Bilateral Filtering** and **Variance-gated Adaptive Unsharp Masking**.

2. **Multi-Modal Feature Extraction:**
   * **HOG (Histogram of Oriented Gradients):** Extracted globally for macro-geometry and on focused inner-crops to capture fine digit strokes.
   * **Concentric Color Histograms:** Hellinger-normalized HSV and LAB distributions split between the outer ring and inner core.
   * **Semantic & Topological Cues:** Custom descriptors targeting specific class features, such as left/right chromatic asymmetry (to isolate the truck cargo box) and Euler hole topology (to detect the '0' loop).

3. **Subspace Fusion & Ensemble Classification:**
   * Features are mapped via a Hellinger power-law and compressed using a hybrid subspace of **PCA** and **Supervised Shrinkage LDA**.
   * The core classifier is a **Validation-Calibrated Soft-Voting Ensemble** combining multiple SVM kernels (RBF, Polynomial) and Pruned ExtraTrees.
   * **Confidence-Gated Specialists** are deployed to resolve specific ambiguities (e.g., a dedicated model just for separating "20" from "30").
   * **Model Compression:** Support vectors and PCA components are quantized to `float16` on disk, keeping the model lightweight.

---

## 3. Training Methodologies & Results Comparison

We experimented with two distinct training strategies to ensure robustness and maximize the autograder's Weighted F1-Score metric. Our final production model uses the **80/20 Calibrated Holdout** strategy.

| Metric / Attribute | 5-Fold Stratified CV | 80/20 Calibrated Holdout (Production Model) |
|:---|:---:|:---:|
| **Validation Scheme** | 5-Fold Out-of-Fold (6,960 imgs) | 20% Unseen Stratified Holdout (1,392 imgs) |
| **Overall Accuracy** | $98.52\% \pm 0.27\%$ | **$98.99\%$** |
| **Weighted F1-Score (Grader)** | $98.52\% \pm 0.27\%$ | **$98.99\%$** |
| **Macro F1-Score** | $97.66\%$ | **$97.97\%$** |
| **Class 1 $\rightarrow$ Class 2 Errors**| $29 / 2,220$ ($1.31\%$) | **$0 / 444$ ($0.00\%$)** |
| **Archive Size (`model.zip`)** | $41.19\text{ MB}$ | **$13.20\text{ MB}$** |

*The production model successfully eliminates the major confusion bottleneck between Speed Limit 30 and No Heavy Trucks while remaining well under typical repository size limits.*

---

## 4. Repository Structure

```text
.
├── .gitignore                  # Excludes virtual envs, datasets, and temporary outputs
├── README.md                   # Concise project summary, architecture & results
├── PROJECT_MASTER_PLAN.md      # Initial architectural planning document
├── requirements.txt            # Pinned Python dependencies (<5.0.0 OpenCV for HOG support)
├── req.txt                     # Grader notebook dependency file
├── model.zip                   # Trained, quantized production model archive (13.20 MB)
├── predict.py                  # Autograder CLI entry point (--input-dir, --output-csv)
├── train.py                    # Production 80/20 calibrated training & 100% refit script
├── train_5_fold_cross_val.py   # 5-Fold Stratified Cross-Validation training script
├── EDA.py                      # Comprehensive Exploratory Data Analysis & chart generator
└── src/
    ├── __init__.py
    ├── config.py               # Centralized constants, ROI slices, and HOG/CLAHE params
    ├── preprocessing.py        # White balance, LAB-CLAHE, Bilateral filter, Unsharp mask
    ├── features.py             # 3-tier HOG, Concentric Color, Truck & Digit Topology cues
    ├── augmentation.py         # Label-safe classical geometric & photometric augmentation
    └── utils.py                # Safe image I/O, MD5 deduplication, and dHash grouping
```

---

## 5. How to Run

### Environment Setup
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run Inference (Autograder Command)
```bash
python predict.py --input-dir "<path_to_test_images>" --output-csv predictions.csv
```
