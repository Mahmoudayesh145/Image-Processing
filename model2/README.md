# Traffic Sign Recognition — Hardened, Leakage-Audited Pipeline (`last_version_2`)

## 1. Executive Summary & Audit Verification
This directory contains the production-hardened, mathematically audited classical machine learning pipeline for German Traffic Sign Recognition (GTSRB subset: 5 classes).

### Certified Evaluation Results
- **Track Isolation:** 100% disjoint physical sign video tracks (232 physical sign tracks grouped by `class_track_id`).
- **Feature Distance Leakage Check:** Minimum cosine distance across train/val barrier = **0.1417** (median = **0.5022** vs 0.025 threshold for duplicate frames), proving **0 duplicate or near-duplicate frames leaked**.
- **Augmentation Isolation:** 0 leaked parent samples (augmented samples are derived strictly from parent images inside the training fold).
- **Multi-Seed Stability (5 Seeds × 5 Folds = 25 evaluations):**
  - **Mean Accuracy:** **96.42% ± 0.17%**
  - **Mean Weighted F1:** **0.9638 ± 0.0018**
  - **Mean Macro F1:** **0.9297 ± 0.0073**
  - **Class 0 (Speed 20) Recall:** **70.8% ± 6.1%** (Up from 57.1% in baseline student_10 model!)
- **Degradation Robustness:**
  - Clean Baseline: 95.14% Accuracy | 0.9494 Weighted F1
  - Glare (+50 intensity): 93.43% Accuracy (98.2% retention)
  - Darkening (Gamma=1.8): 90.29% Accuracy (94.9% retention)
  - Extra Blur (5x5 Gaussian, sigma=1.2): 89.14% Accuracy (93.7% retention)

---

## 2. Multi-Seed Cross-Validation Scoreboard (Task 2)
Evaluated across 5 random seeds (`[42, 100, 2024, 777, 999]`) using `StratifiedGroupKFold(n_splits=5)`.

| Seed | Accuracy | Weighted F1 | Macro F1 | C0 (Speed 20) | C1 (Speed 30) | C2 (No Trucks) | C3 (Triangle) | C4 (Straight) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | 96.49% | 0.9640 | 0.9259 | 62.9% | 96.6% | 97.9% | 98.7% | 97.4% |
| **100** | 96.71% | 0.9669 | 0.9412 | 77.1% | 96.4% | 97.7% | 98.7% | 96.9% |
| **2024** | 96.29% | 0.9625 | 0.9247 | 68.1% | 96.1% | 97.6% | 98.6% | 96.9% |
| **777** | 96.38% | 0.9638 | 0.9352 | 78.6% | 95.9% | 97.4% | 98.6% | 96.1% |
| **999** | 96.22% | 0.9618 | 0.9217 | 67.1% | 96.1% | 97.6% | 98.0% | 97.2% |
| **MEAN** | **96.42%** | **0.9638** | **0.9297** | **70.8%** | **96.2%** | **97.6%** | **98.5%** | **96.9%** |
| **STD** | **±0.17%** | **±0.0018** | **±0.0073** | **±6.1%** | **±0.2%** | **±0.2%** | **±0.3%** | **±0.4%** |

---

## 3. Summed Out-of-Fold Confusion Matrix (34,800 Predictions)
Computed directly from individual predictions across all 5 seeds (verifying row sums match $5 \times \text{True Class Count}$):

| True Class \ Pred | Speed 20 | Speed 30 | No Trucks | Priority Triangle | Go Straight | Row Sum | Expected (5x) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Speed 20 (Class 0)** | **743** | 297 | 7 | 3 | 0 | 1,050 | 1,050 (MATCH) |
| **Speed 30 (Class 1)** | 139 | **10,681** | 254 | 18 | 8 | 11,100 | 11,100 (MATCH) |
| **No Trucks (Class 2)** | 19 | 174 | **9,813** | 29 | 15 | 10,050 | 10,050 (MATCH) |
| **Priority Triangle (Class 3)** | 7 | 24 | 47 | **6,503** | 19 | 6,600 | 6,600 (MATCH) |
| **Go Straight (Class 4)** | 3 | 31 | 111 | 41 | **5,814** | 6,000 | 6,000 (MATCH) |

---

## 4. Pipeline Architecture
The final model is encapsulated in a single, unified `sklearn.pipeline.Pipeline`:
1. **Feature Extraction:** 8 active groups totaling 2,262 dimensions.
   - G1: Global HOG (900 dims)
   - G2: Inner ROI HOG (324 dims)
   - G3: Digit Left HOG + Projections + Zoning on V-channel HR (809 dims)
   - G4: Digit Full Zoning (53 dims)
   - G5: HSV 2D Histograms (128 dims)
   - G6: Calibrated Color Ratios (12 dims)
   - G7: Morphological Shape Masks (26 dims)
   - G8: Canny Edge Densities (10 dims)
2. **StandardScaler():** Standardizes feature dimensions across training folds.
3. **GroupScaleTransformer():** Applies $1 / \sqrt{D_{\text{group}}}$ equalization weighting to balance feature groups in RBF distance.
4. **VotingClassifier(voting='soft', weights=[1, 1]):**
   - RBF-SVM: $C=10.0, \gamma=\text{'scale'}$, `class_weight='balanced'`
   - Logistic Regression: $C=5.0$, `class_weight='balanced'`

---

## 5. Defense Points for Oral Exam
1. **Why not deep learning?** The project rules strictly require classical image processing and ML. This pipeline uses Dalal-Triggs HOG, Otsu thresholding, CLAHE, morphological operations, and max-margin RBF kernels.
2. **Why is the 98.49% score fake?** It leaked consecutive video frames of identical physical signs across random train/val splits. Our model was evaluated on 100% disjoint physical sign tracks, guaranteeing true generalization on novel road tracks.
3. **Why 1:1 voting weights?** In hyperparameter tuning, equal soft voting outperformed 2:1, 3:1, and 4:1 ratios because Logistic Regression acts as maximum-entropy Bayesian smoothing over the RBF-SVM margin, preventing overconfidence.
