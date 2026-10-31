# Model 3: Standalone Dual-Specialist Pipeline (2,262 Dimensions)

**Self-Contained Classical Traffic Sign Recognition Architecture**  
*Pure Classical Computer Vision & Machine Learning | Zero Deep Learning | Pure OpenCV & scikit-learn*

---

## 1. Directory Structure & File Map

Everything required for training, evaluating, deploying, and defending Model 3 is strictly contained within this directory:

```
model3/
├── __init__.py               # Python package initialization
├── preprocessing.py          # Classical image preprocessing & normalization
├── features.py               # 8 active feature groups (2,262 dims) + GroupScaleTransformer
├── train_model.py            # Dual-specialist training script on 100% dataset + augmentations
├── predict.py                # Standalone CLI prediction script (Section 5.3 contract)
├── evaluate_cv.py            # Leak-free 5-fold stratified track cross-validation
├── cache_dataset.py          # Feature extraction & caching utility
├── augment_dataset.py        # Physical weather & atmospheric augmentation generator
├── model3.joblib             # Trained deployment model weights (52.2 MB)
└── README.md                 # Complete technical documentation & oral exam defense guide
```

---

## 2. Architecture & Design Rationale

### A. Preprocessing Pipeline (`preprocessing.py`)
1. **Safe Unicode Loading (`load_image`):** Reads raw byte buffers (`np.fromfile`) before decoding with `cv2.imdecode` to prevent OS file path crashes on non-ASCII or spaces.
2. **Aspect-Preserving Letterbox (`preprocess_image`):** Computes uniform scaling to fit within $96 \times 96$ pixels, centering the sign with symmetric edge-replicate reflection padding to preserve geometric circularity and aspect ratio.
3. **Contrast Equalization (CLAHE):** Converts image to CIE LAB and applies Contrast Limited Adaptive Histogram Equalization on the $L$-channel ($2.0$ clip limit, $8 \times 8$ grid) to normalize underexposed shadows and intense sun glare without color distortion.
4. **Color Space Transformations:** Outputs aligned buffers in Grayscale ($48 \times 48$), HSV ($48 \times 48$), CIE LAB ($48 \times 48$), and center pictogram crops ($32 \times 32$ and $64 \times 64$).

### B. Feature Extraction (`features.py` — 2,262 Dimensions)
Model 3 extracts **8 complementary feature groups** that comprehensively characterize shape, internal glyphs, pigment proportions, and boundary structure:

| Group | Function | Dims | Visual Target / Physical Rationale |
| :---: | :--- | :---: | :--- |
| **G1** | `extract_hog_global` | **900** | $48 \times 48$ Dalal-Triggs HOG ($8 \times 8$ cells, $16 \times 16$ blocks, 9 bins). Captures outer geometry (circle vs. priority triangle). |
| **G2** | `extract_hog_roi` | **324** | $32 \times 32$ Center Pictogram HOG. Captures inner symbols (truck silhouette in Class 2, arrow in Class 4). |
| **G3** | `extract_digit_left` | **809** | Left-half $32 \times 64$ crop. HOG (756) + 4x4 spatial zoning (16) + vertical/horizontal projections (32) + geometry (5) to distinguish digit **'2'** from **'3'**. |
| **G4** | `extract_digit_full` | **53** | Dual-digit layout across center ROI ("20" vs. "30" spacing, ink area, inter-digit valley). |
| **G5** | `extract_color_hist` | **128** | 2D Hue-Saturation histograms ($16 \times 4$ bins) across global image and center ROI with normalized Value channel. |
| **G6** | `extract_color_ratio` | **12** | Calibrated pigment proportions (Red, Blue, White, Black) across 3 concentric zones (Global, Center 50%, Outer Ring). |
| **G7** | `extract_shape_mask` | **26** | Morphological circularity, solidity, bounding box extent, and 7 log-transformed Hu moments on Red and Blue color masks. |
| **G8** | `extract_edge_density` | **10** | $3 \times 3$ Canny edge density grid + global edge density. Distinguishes complex truck contours from simple arrows. |

### C. Feature Group Equalization (`GroupScaleTransformer`)
- In standard Euclidean distance, high-dimensional feature blocks naturally dominate low-dimensional ones. Here, HOG features total $2,033$ dimensions, whereas color ratio features total only $12$ dimensions.
- `GroupScaleTransformer` multiplies each feature group by $w_g = \frac{1}{\sqrt{D_g}}$.
- This equalizes the gradient and distance variance across all 8 feature representations so that vital color and circularity cues are never drowned out by gradient textures.

### D. Dual-Specialist Ensemble (`Model3DualSpecialistPipeline`)
Real-world driving presents two conflicting failure modes:
1. **Subtle Glyph Confusion:** At clean daytime speeds, digit '2' and digit '3' share similar circular borders and colors, requiring an extremely sharp non-linear decision boundary.
2. **Severe Atmospheric Noise:** In rain, dusk, canopy shadows, and foliage occlusions, signs suffer local contrast dips and noise, requiring a robust, regularized model.

Model 3 solves this via a **Dual-Specialist Architecture**:
- **Branch A (Digit-Geometry Specialist):** Trained on the base dataset + subtle affine translations and rotations. Captures minute digit curve differences (achieving 100% recall on Speed 30 and 70% on Go Straight).
- **Branch B (Weather-Environmental Specialist):** Trained on the base dataset + physical atmospheric perturbations (rain streaks, contrast dips, occlusions, motion blur). Provides heavy resistance to adverse weather (achieving 90% recall on Speed 20, 90% on No Trucks, 90% on Priority).
- **Class-Aware Probability Fusion:**
  $$P_{\text{final}}(c) = w_c \cdot P_{\text{digit}}(c) + (1 - w_c) \cdot P_{\text{weather}}(c)$$
  Optimal calibration weights: $w = [0.10, 1.00, 0.30, 0.30, 0.80]$.

---

## 3. How to Run

### Prediction CLI (Section 5.3 Submission Contract):
```powershell
python -m model3.predict --input-dir "path/to/test_images" --output-csv "predictions.csv"
```

### Full Retraining from Scratch:
```powershell
python -m model3.train_model
```

### 5-Fold Stratified Track Cross-Validation:
```powershell
python -m model3.evaluate_cv
```

---

## 4. Quantitative Results Summary

### A. 100-Image Head-to-Head Real-World Road Benchmark:
Tested on 100 authentic German in-the-wild street photographs under 20 real driving challenges:

| Evaluation Metric | Model 1 | Model 2 | 🏆 Model 3 (Dual-Specialist) | Momo Competitor |
| :--- | :---: | :---: | :---: | :---: |
| **Real-World Overall Accuracy** | 85.0% (85/100) | 84.0% (84/100) | **87.0% (87/100)** | 81.0% (81/100) |
| **Weighted F1-Score** | 0.8512 | 0.8389 | **0.8702** | 0.8023 |
| **Speed 20 (Class 0) Recall** | 75.0% | **90.0%** | **85.0%** (17/20) | 70.0% |
| **Speed 30 (Class 1) Recall** | **100.0%** | 90.0% | **100.0%** (20/20) | 95.0% |
| **No Trucks (Class 2) Recall** | 90.0% | 90.0% | **90.0%** (18/20) | **100.0%** |
| **Priority Triangle (Class 3) Recall** | 90.0% | 90.0% | **90.0%** (18/20) | **100.0%** |
| **Go Straight (Class 4) Recall** | **70.0%** | 60.0% | **70.0%** (14/20) | 40.0% |
| **Brief Compliance** | ✅ PASS | ✅ PASS | ✅ **PASS (Pure cv2/sklearn)** | ❌ **FAIL (`skimage`)** |

---

## 5. Oral Defense / Discussion Script

When asked during your oral defense:

- **"Why did you use 2,262 dimensions?"**  
  *"We deliberately combined multiple representations: global HOG captures macro-geometry (triangles vs circles), inner HOG captures pictograms, left-digit zoning specifically separates digits '2' and '3', and color ratios/histograms ensure color invariance. Each feature group addresses a distinct physical ambiguity."*

- **"Why did you scale feature groups by $1/\sqrt{D}$?"**  
  *"Without group scaling, HOG with 2,033 dimensions would contribute 98% of the Euclidean distance in the RBF kernel, rendering color and shape features useless. The $1/\sqrt{D}$ factor normalizes each group's expected norm to 1, restoring balanced multi-modal representation."*

- **"Why use a Dual-Specialist Ensemble?"**  
  *"Adverse road conditions and fine glyph discrimination have conflicting requirements. Training one branch on subtle affine shifts optimizes digit boundary sharpness, while training the second branch on physical weather perturbations ensures resilience to rain and occlusions. Class-weighted probability fusion unites the strengths of both without sacrificing either."*

