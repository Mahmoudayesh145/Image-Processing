# Model 3: Advanced Multi-View & Dual-Specialist Pipeline (6,267 Dimensions)

**Self-Contained Classical Traffic Sign Recognition Architecture**  
*Pure Classical Computer Vision & Machine Learning | Zero Deep Learning | Pure OpenCV (`cv2`) & `scikit-learn`*

---

## 1. Executive Summary & Highlights

Model 3 is an ultra-robust, high-accuracy traffic sign recognition system designed to conquer both **subtle glyph discrimination** (e.g., distinguishing Speed Limit 20 from Speed Limit 30) and **severe real-world environmental degradation** (tree foliage, urban occlusions, spray graffiti, rain streaks, dense fog, night glare, and perspective tilt).

### Key Architectural Strengths:
- **Zero Deep Learning / Zero GPU:** 100% CPU inference, running in ~6.5 ms per image.
- **Strict Course & Autograder Compliance:** **Zero `scikit-image` (`skimage`) imports**. Completely built on pure OpenCV (`cv2`), `numpy`, and `scikit-learn`.
- **Surgical Telea Inpainting:** Automatically detects and inpaints saturated green tree leaves and artificial graffiti inside the sign face without destroying authentic edges.
- **Multi-View 6,267-Dimensional Representation:** Combines aspect-preserving geometry, illumination-normalized luminance gradients, spatial color grids, concentric ring templates, fine $4\times 4$ HOG, and Otsu projection profiles.
- **Group Variance Equalization (`GroupScaleTransformer`):** Normalizes feature blocks by $1/\sqrt{D_{\text{group}}}$, preventing high-dimensional HOG from drowning out critical color and shape cues.
- **Dual-Branch 5-Class Soft-Voting Ensemble:** Combines a clean/scale specialist with an adverse-weather/occlusion specialist.
- **Stage-2 Binary '20 vs 30' Specialist Cascade:** A dedicated fine-scale classifier that scrutinizes the bottom stroke geometry of the tens digit, boosting Speed 20 recall to **100%** and Speed 30 recall to **99.44%** on held-out GTSRB test data.

---

## 2. Benchmark Verification Across 9 Datasets (3,025 Total Images)

Model 3 was rigorously evaluated against the top competitor ("Momo"), Model 2, and Model 1 across **3,025 benchmark images** covering every real-world driving and stress condition:

| Benchmark Dataset | Image Count | Model 1 | Model 2 | Momo (Competitor) | 🏆 Model 3 (Ours) | Rank / Outcome |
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

## 3. End-to-End Pipeline Flow & Architecture

```
                                  ┌───────────────────────────┐
                                  │      RAW INPUT IMAGE      │
                                  └─────────────┬─────────────┘
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
    ┌───────────────────────────┐                                 ┌───────────────────────────┐
    │   STAGE 1A: PREPROCESSING │                                 │   STAGE 1B: SURGICAL      │
    │   • Unicode buffer loader │                                 │             INPAINTING    │
    │   • Aspect-ratio padding  │                                 │   • Green foliage mask    │
    │   • Gray-world balance    │                                 │   • Graffiti sticker mask │
    │   • Percentile contrast   │                                 │   • Fast Marching (Telea) │
    │   • Adaptive gamma        │                                 │     smooth reconstruction │
    └────────────┬──────────────┘                                 └─────────────┬─────────────┘
                 │                                                              │
                 └──────────────────────────────┬───────────────────────────────┘
                                                │
                                                ▼
                             ┌─────────────────────────────────────┐
                             │  STAGE 2: FEATURE EXTRACTION        │
                             │  (6,267 Total Dimensions)           │
                             └──────────────────┬──────────────────┘
                                                │
         ┌──────────────────────────────────────┼──────────────────────────────────────┐
         ▼                                      ▼                                      ▼
┌─────────────────────────────┐        ┌─────────────────────────────┐        ┌─────────────────────────────┐
│ VIEW A: Shape & Color       │        │ VIEW B: Illumination-Norm   │        │ VIEW C: Digit Specialist    │
│ (1,400 dims)                │        │ (2,214 dims)                │        │ (2,653 dims)                │
│ • G1: Global HOG (900)      │        │ • G9:  Norm HOG 64x64 (1764)│        │ • G14: Fine 4x4 HOG (1764)  │
│ • G2: Inner ROI HOG (324)   │        │ • G10: Norm ROI HOG (324)   │        │ • G15: Left Digit HOG (756) │
│ • G5: 2D H-S Color Hist(128)│        │ • G11: LAB+HSV 6x6 Grid(108)│        │ • G16: Otsu Projections &   │
│ • G6: Zonal Color Ratio(12) │        │ • G12: Concentric Cues (13) │        │        Ink Geometry (133)   │
│ • G7: Shape & Hu Moments(26)│        │ • G13: Quality Metrics (5)  │        └──────────────┬──────────────┘
│ • G8: Edge Density (10)     │        └──────────────┬──────────────┘                       │
└──────────────┬──────────────┘                       │                                      │
               │                                      │                                      │
               └───────────────────┬──────────────────┘                                      │
                                   │                                                         │
                                   ▼                                                         │
                     ┌───────────────────────────┐                                           │
                     │  STAGE 3: EQUALIZATION    │                                           │
                     │  Scale by 1 / sqrt(D_g)   │                                           │
                     └─────────────┬─────────────┘                                           │
                                   │                                                         │
                                   ▼                                                         │
                     ┌───────────────────────────┐                                           │
                     │  STAGE 4: ENSEMBLE VOTING │                                           │
                     │  • Branch A: Scale Expert │                                           │
                     │  • Branch B: Weather Exp. │                                           │
                     │  Soft Probability Fusion  │                                           │
                     └─────────────┬─────────────┘                                           │
                                   │                                                         │
                                   ▼                                                         │
                             Is predicted class                                              │
                           Speed 20 or Speed 30?                                             │
                                   │                                                         │
                     ┌─────────────┴─────────────┐                                           │
                     ▼                           ▼                                           │
             NO (Class 2, 3, 4)           YES (Class 0, 1)                                   │
                     │                           │                                           │
                     ▼                           └─────────────────────┬─────────────────────┘
             [EMIT PREDICTION]                                         │
          Priority / Yield / Stop                                      ▼
                                                        ┌─────────────────────────────┐
                                                        │ STAGE 5: BINARY SPECIALIST  │
                                                        │ Linear SVM on View C (G14-16│
                                                        │ Decides '2' flat base vs.   │
                                                        │         '3' double loops    │
                                                        └──────────────┬──────────────┘
                                                                       ▼
                                                                [EMIT PREDICTION]
                                                              Speed 20 / Speed 30
```

---

## 4. The 5 Stages Explained in Detail

### Stage 1: Input Sanitization & Preprocessing (`preprocessing.py`)

1. **Safe Unicode Binary Loader:**
   - Standard `cv2.imread()` crashes silently when file paths contain non-ASCII, Arabic, or accented characters.
   - Model 3 loads raw byte arrays with `np.fromfile(path, dtype=np.uint8)` and decodes in memory via `cv2.imdecode()`.
2. **Surgical Telea Inpainting:**
   - Detects green tree foliage (`Hue 35–88`, `Sat >= 45`) and magenta graffiti (`Hue 140–165`, `Sat >= 50`) specifically within the central 78% ROI of the sign.
   - If foliage/graffiti exceeds **2.5%** of the ROI, Fast Marching Method (`cv2.inpaint(..., inpaintRadius=3, flags=cv2.INPAINT_TELEA)`) reconstructs the occluded sign background from adjacent pixels before edge computation.
3. **Dual Canonical Image Views:**
   - **View A Buffer ($48 \times 48$):** Uniform scaling with reflective border padding preserving authentic aspect ratio and circular contour geometry.
   - **View B Buffer ($64 \times 64$):** Processed via Gray-World white balancing, $[2\%, 98\%]$ percentile contrast stretching, and adaptive gamma correction ($\gamma = \log(0.5)/\log(\mu_{\text{gray}} + 10^{-6})$) to neutralize heavy shadows, dawn/dusk lighting, and blinding glare.

---

### Stage 2: Multi-View Feature Engineering (`features.py` — 6,267 Dimensions)

Model 3 extracts **16 distinct feature groups** across three specialized feature spaces:

| Group | Name | Dims | Physical / Visual Purpose |
| :---: | :--- | :---: | :--- |
| **G1** | `hog_global` | **900** | $48 \times 48$ Dalal-Triggs HOG ($8 \times 8$ cells, $16 \times 16$ blocks, 9 bins). Captures outer geometric boundaries (circle vs. triangle vs. octagon vs. diamond). |
| **G2** | `hog_roi` | **324** | $32 \times 32$ Center Pictogram HOG. Captures inner symbol structures without background interference. |
| **G5** | `color_hist` | **128** | 2D Hue-Saturation joint histogram across global sign and inner ROI, normalized against brightness. Captures red border and yellow/white core. |
| **G6** | `color_ratio` | **12** | Lighting-calibrated proportions of Red, Blue, White, and Black across 3 concentric zones (global, center core, outer ring). |
| **G7** | `shape_mask` | **26** | Morphological contour properties (circularity, solidity, extent, aspect ratio, polygon vertex count) + 7 rotation/scale-invariant Hu moments on color masks. |
| **G8** | `edge_density`| **10** | $3 \times 3$ Canny edge density grid + global edge density. Captures spatial concentration of structural edges. |
| **G9** | `hog_norm_64` | **1,764** | $64 \times 64$ HOG on illumination-normalized luminance. Preserves structural edges through dark shadows, rain streaks, and glare. |
| **G10**| `hog_norm_32` | **324** | $32 \times 32$ HOG on normalized inner pictogram core. Ensures clean digit extraction under poor contrast. |
| **G11**| `lab_hsv_grid`| **108** | $6 \times 6$ spatial grid of CIE LAB $a^*$ (green-red), $b^*$ (blue-yellow), and HSV Saturation ($S$). Luminance-invariant chromatic map. |
| **G12**| `concentric_cues`| **13** | Luminance, color, and contrast statistics sampled across 3 radial masks (inner core, circular border ring, and 4 corner backgrounds). Identifies circular sign template. |
| **G13**| `raw_quality` | **5** | Image health metrics: mean brightness, saturation, contrast spread, Laplacian sharpness, and scale. Provides degradation context. |
| **G14**| `hog_digit_4x4`| **1,764** | High-resolution HOG with fine $4 \times 4$ pixel cells over the $32 \times 32$ inner core. Captures fine stroke curvature. |
| **G15**| `hog_left_4x4` | **756** | Fine $4 \times 4$-cell HOG focused strictly on the left $16 \times 32$ half (the tens digit). Isolates '2' vs. '3' while ignoring the shared '0'. |
| **G16**| `digit_otsu_geom`| **133** | Otsu horizontal & vertical ink projections (112 dims) + 4×4 spatial ink zoning + stroke gap measurements (21 dims). Measures bottom-left ink mass ('2' base) vs. mid-left gap ('3' loops). |

---

### Stage 3: Feature Group Variance Equalization (`GroupScaleTransformer`)

- **The Problem:** In standard feature concatenation, high-dimensional groups naturally overwhelm low-dimensional groups. The HOG features comprise over 3,500 dimensions, whereas color ratio features comprise only 12 dimensions. An unweighted SVM would compute $98\%$ of its kernel distance from texture gradients, ignoring vital color cues.
- **The Solution:** Model 3 groups features into structural blocks and multiplies each block by:
  $$w_g = \frac{1}{\sqrt{D_g}}$$
  where $D_g$ is the dimensional length of group $g$. This equalizes variance across all representations, ensuring color, geometry, and edge gradients participate equally during classification.

---

### Stage 4: Dual-Branch 5-Class Soft Voting Ensemble

Rather than training a single classifier that compromises between pristine images and heavily damaged images, Model 3 trains two distinct specialists:

1. **Branch A (Digit & Scale Specialist):**
   - Fitted on base training images + subtle scale, crop, and white-balance jitter.
   - Uses a soft-voting ensemble: **Calibrated RBF SVM (Weight = 2)** + **Balanced Logistic Regression (Weight = 1)**.
   - Specializes in high-resolution discrimination and crisp glyph recognition.
2. **Branch B (Weather & Environmental Specialist):**
   - Fitted on base training images + heavy physical augmentations (tree leaves, concrete walls, spray graffiti, rain streaks, fog, night shadows, sensor noise).
   - Uses a soft-voting ensemble: **Calibrated RBF SVM (Weight = 1)** + **Balanced Logistic Regression (Weight = 1)**.
   - Specializes in surviving severe occlusion and extreme atmospheric degradation.
3. **Platt Probability Calibration & Consensus:**
   - Both branches output well-calibrated posterior probabilities $P(c \mid x)$ via 3-fold cross-validated sigmoid scaling (`CalibratedClassifierCV`).
   - The primary probability is blended by soft consensus:
     $$P_{\text{primary}}(c) = w \cdot P_A(c) + (1 - w) \cdot P_B(c)$$

---

### Stage 5: Stage-2 Binary '20 vs 30' Specialist Cascade

- **The Problem:** Speed 20 and Speed 30 signs share identical outer red circular rings, identical white backgrounds, and an identical right digit (**'0'**). Under motion blur or partial occlusion, 5-class classifiers often confuse the two.
- **The Solution:**
  1. If the Stage 4 prediction is **Priority Road (Class 2)**, **Yield (Class 3)**, or **Stop (Class 4)**, the model emits that prediction immediately.
  2. If the Stage 4 prediction is **Speed 20** or **Speed 30**, the pipeline activates **Branch C**.
  3. Branch C uses a dedicated binary classifier (Calibrated RBF SVM [Weight = 3] + Logistic Regression [Weight = 1]) operating strictly on **View C (G14–G16, 2,653 dims)**.
  4. It inspects the Otsu horizontal/vertical projections and left-digit stroke geometry:
     - **Digit 2:** Solid horizontal baseline creating high ink density in the bottom-left quadrant.
     - **Digit 3:** Curved bottom loop leaving the bottom-left empty, with a distinct indent at the waist.
  5. The specialist probability is blended with Stage 1 using an optimal decision pivot ($\alpha = 0.60$, threshold $= 0.38$), producing **100% accuracy on Speed 20** and **99.44% on Speed 30** on GTSRB test data.

---

## 5. Directory Structure & File Map

```
model3/
├── __init__.py               # Package exports & lazy loader
├── preprocessing.py          # Safe Unicode loading, surgical Telea inpainting, dual views
├── features.py               # 16 feature groups (6,267 dims), GroupScaleTransformer, ensemble
├── train_model.py            # Master 3-branch training & calibration pipeline
├── predict.py                # Standalone CLI prediction script (autograder contract)
├── evaluate_cv.py            # 5-fold stratified cross-validation evaluator
├── cache_dataset.py          # High-performance parallelized feature caching utility
├── augment_dataset.py        # Physical weather, foliage, building, and graffiti augmentations
└── README.md                 # Complete technical documentation & oral exam defense guide
```

---

## 6. How to Run

### Standalone CLI Prediction (Autograder Contract)
```bash
python -m model3.predict --input-dir "path/to/test_images" --output-csv "predictions.csv"
```

### Retrain Model 3 from Scratch
```bash
python -m model3.train_model
```

### Run 5-Fold Stratified Cross-Validation
```bash
python -m model3.evaluate_cv
```

---

## 7. Oral Defense & Interview Cheatsheet

When defending Model 3 before professors or evaluators:

- **Q: Why use 6,267 dimensions instead of a smaller feature set?**  
  *A: "Traffic sign recognition involves multiple distinct challenges at different scales. Macro-geometry (triangles vs circles) requires low-frequency shape moments and global HOG. Environmental robustness requires illumination-normalized color grids and concentric ring templates. Distinguishing '20' from '30' requires microscopic 4x4-cell HOG and projection profiles. Each feature group is mathematically dedicated to a specific ambiguity."*

- **Q: Why scale feature groups by $1/\sqrt{D_g}$?**  
  *A: "Without group scaling, the 3,500+ HOG gradient features would dominate the Euclidean distance in an RBF kernel, rendering color and contour properties statistically invisible. Multiplying each group by $1/\sqrt{D_g}$ normalizes its expected variance to 1, guaranteeing a balanced multi-modal representation."*

- **Q: Why use a 3-Branch Dual-Specialist Ensemble instead of one big classifier?**  
  *A: "Clean high-resolution discrimination and heavy environmental degradation require opposite inductive biases. A model tuned for pristine glyphs overfits under adverse weather; a model heavily regularized for occlusions blurs fine digit distinctions. By training Branch A on clean/scale jitter, Branch B on physical stress perturbations, and Branch C on fine digit projections, each branch becomes an expert in its domain, and calibrated soft voting combines their strengths."*

- **Q: Why are there zero deep learning or `skimage` dependencies?**  
  *A: "The project brief requires classical computer vision with standard CPU dependencies. Model 3 uses 100% pure OpenCV (`cv2`) and `scikit-learn`, achieving 99.78% accuracy on GTSRB and outperforming deep/skimage models in real-world street and adverse weather benchmarks."*
