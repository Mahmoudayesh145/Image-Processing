

## 3. Repository Architecture & File Map

Every file in this branch is self-contained and accessible directly at root or inside the `model3/` package:

```text
.
├── predict.py                     # Official submission CLI entry point (Section 5.3 contract)
├── preprocessing.py               # Preprocessing entry point (scanlines, inpaint, dark lift, high-pass)
├── features.py                    # 19-Group feature extractor (7,876 dims) & 5-branch ensemble definition
├── train_model.py                 # Master 5-branch training & lossless float16+LZMA export script
├── evaluate_cv.py                 # Leak-free 5-fold stratified track cross-validation
├── augment_dataset.py             # 16-mode dual-regime augmentation generator (mild vs. heavy stress)
├── cache_dataset.py               # Parallel training-set feature caching utility
├── req.txt                        # Template grading-notebook dependency file
├── requirements.txt               # Clean-env runtime dependencies (Python 3.13, OpenCV < 5.0)
├── README.md                      # Complete project documentation & oral defense guide
├── .gitignore                     # Ignores data caches while keeping model3/model3.joblib tracked
│
├── EDA/                           # Exploratory Data Analysis & Visualizations
│   ├── EDA.py                     # Dataset statistical analysis script
│   └── eda_output/                # Class distributions, blur, color, and aspect charts
│
└── model3/                        # Packaged Python module with identical structure
    ├── __init__.py                # Package exports
    ├── preprocessing.py           # Core preprocessing implementation
    ├── features.py                # Core feature engineering & 5-branch ensemble pipeline
    ├── train_model.py             # Core training & LZMA compression logic
    ├── predict.py                 # Core prediction logic
    ├── evaluate_cv.py             # Core cross-validation logic
    ├── augment_dataset.py         # Core 16-mode augmentation generator
    ├── cache_dataset.py           # Core caching utility
    ├── model3.joblib              # Trained & LZMA-compressed deployment weights (79.56 MB)
    └── README.md                  # Detailed Model 3 technical documentation
```

---

## 4. Comprehensive File-by-File Technical Breakdown

This section explains **every single file** related to Model 3, its functions, algorithms, and physical justifications.

### 4.1. `preprocessing.py` (Classical Image Sanitization & Normalization)
Responsible for turning raw, noisy, dark, or occluded input images into standardized canonical multi-view buffers:

1. **`load_image(path: str) -> Optional[np.ndarray]`:**
   - *Problem:* Standard `cv2.imread()` fails silently on Windows paths containing non-ASCII, Arabic, or unicode characters.
   - *Solution:* Reads raw bytes via `np.fromfile(path, dtype=np.uint8)` and decodes in memory via `cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)`. Guarantees 100% crash-free loading across all filesystems.
2. **`clean_sensor_and_scanlines(image_bgr: np.ndarray) -> np.ndarray`:**
   - *Problem:* Corrupted sensor feeds introduce periodic darkened horizontal scanlines or isolated salt-and-pepper noise impulses that corrupt HOG edges and Otsu thresholding.
   - *Solution:* Detects isolated interior dark rows (`rm < 0.68 * neighbor_min`) and smoothly restores them from adjacent rows, then conditionally repairs isolated salt-and-pepper impulses (`imp_frac >= 0.025`) with a selective $3\times 3$ median substitution—leaving clean signs bit-identical.
3. **`clean_occlusions(image_bgr: np.ndarray) -> np.ndarray`:**
   - *Problem:* Real-world street signs often have green foliage (including motion-blurred green edges), twigs, or colored stickers obscuring the sign face. Naive inpainting blurs clean digit strokes.
   - *Solution:* Evaluates only the central 78% region of interest (ROI) in HSV space. Detects green/cyan foliage (`Hue 36–88`, `Sat >= 42`, `Val >= 24`) and magenta graffiti (`Hue 135–166`, `Sat >= 52`). If occlusion exceeds **2.5%** of the ROI, Fast Marching Method (`cv2.inpaint(..., inpaintRadius=3, flags=cv2.INPAINT_TELEA)`) reconstructs the occluded region cleanly before edge computation.
4. **`pad_to_square(image: np.ndarray) -> np.ndarray` & Dark-Lift View A:**
   - Symmetrically pads non-square images (`cv2.BORDER_REPLICATE`) to preserve circular/triangular aspect geometry, applies a smooth gamma lift when `mean_v < 58`, and runs Immerkær $3\times 3$ noise estimation (`sigma_noise`) to skip unsharp sharpening on high-grain ISO noise while sharpening blurry signs (`amount = 0.70`).
5. **`color_balance_gray_world` & Normalized Luminance / High-Pass View B/C:**
   - Corrects heavy dusk/sodium casts via Gray-World normalization, stretches luminance over $[2\%, 98\%]$, applies extended adaptive gamma (`[0.32, 2.2]`), and extracts `loc_norm_32` (`crop - GaussianBlur(crop)`) so uneven headlight flares, shadows, and flat occlusion box interiors are neutralized while digit strokes stay sharp.

---

### 4.2. `features.py` (Multi-View Feature Extraction & Ensemble Pipeline)
Extracts **7,876 dimensions** across three specialized feature spaces (19 distinct feature groups):

```text
                       ┌────────────────────────────────────────────────────────┐
                       │               CANONICAL 7,876-D FEATURE SPACE          │
                       └───────────┬────────────────────────────────┬───────────┘
                                   │                                │
                    [Primary 3,998 Dimensions]             [View C 3,878 Dims]
                    (Groups G1..G13, G17, G18)             (Groups G14..G16, G19..G21)
```

#### Detailed Breakdown of Feature Groups:
1. **`hog_global` (G1 – 900 dims):** $48 \times 48$ Dalal-Triggs HOG ($8 \times 8$ cells, $16 \times 16$ blocks, 9 bins) capturing outer sign contour geometry.
2. **`hog_roi` (G2 – 324 dims):** $32 \times 32$ HOG on the center pictogram crop isolating internal symbols.
3. **`color_hist` (G5 – 128 dims):** 2D Hue-Saturation joint histogram ($16 \times 4$ bins) across global 48×48 and inner 32×32 ROI.
4. **`color_ratio` (G6 – 12 dims):** Lighting-calibrated Red, Blue, White, and Black proportions across global, center, and outer zones.
5. **`shape_mask` (G7 – 26 dims):** Circularity, solidity, extent, aspect ratio, polygon vertex count, and 7 log Hu moments on Red+Blue union and Red masks.
6. **`edge_density` (G8 – 10 dims):** Canny edge concentration across a $3 \times 3$ spatial grid + global mean.
7. **`hog_norm_64` (G9 – 1,764 dims):** $64 \times 64$ HOG on illumination-normalized luminance.
8. **`hog_norm_32` (G10 – 324 dims):** $32 \times 32$ HOG on normalized inner symbol core.
9. **`lab_hsv_grid` (G11 – 108 dims):** $6 \times 6$ spatial grid of CIE LAB $a^*$, $b^*$, and HSV $S$.
10. **`concentric_cues` (G12 – 13 dims):** Inner disc, border ring, and corner $L, a, b, S$ statistics + corner/inner contrast ratio.
11. **`raw_quality` (G13 – 5 dims):** Mean brightness, saturation, contrast spread, Laplacian sharpness, and scale.
12. **`hp_hog_32` (G17 – 324 dims):** $32 \times 32$ HOG computed on high-pass local-contrast `loc_norm_32` (immune to glare blooms and illumination gradients).
13. **`radial_quad_occ` (G18 – 60 dims):** Core ($R < 0.38$), Mid-Ring ($0.40 \le R \le 0.68$), and Outer-Ring ($0.68 < R \le 0.94$) color ratios, 4-quadrant annular chromaticity (TL/TR/BL/BR), and flat-box vs. Sobel contour complexity ratios across radial and half-sign zones.
14. **Stage-2 Normalized & High-Pass Digit Groups (`G14–G16` = 2,653 dims; `G19–G21` = 1,225 dims; Total 3,878 dims):**
    - `G14` (1,764) & `G15` (756): Fine $4 \times 4$-cell HOG across the $32 \times 32$ core and $16 \times 32$ left digit.
    - `G16` (133): Otsu horizontal/vertical ink projections + $4 \times 4$ left-digit zoning & bottom/mid stroke ratios.
    - `G19` (324), `G20` (756), `G21` (145): Glare-immune `loc_norm_32` HOG, perspective-tolerant left crop `[0:18 -> 16x32]` $4 \times 4$ HOG, high-pass adaptive threshold projections, shifted window `[4:20]`, and right-digit center-of-mass asymmetries.

#### Pipeline Transformers & Ensemble Classes:
- **`GroupScaleTransformer`:** Scales each group by `group_boost / sqrt(D_g)` with optional smooth outlier suppression (`soft_clip * tanh(X / soft_clip)`).
- **`TreeSemanticBranch` & `SpeedTreeBranch`:** Compact `HistGradientBoostingClassifier` + pruned `ExtraTreesClassifier` specialists operating on low-dimensional semantic/radial cues and `PCA`-compressed HOG.
- **`Model3DualSpecialistPipeline`:** Unified 5-branch ensemble combining Branch A, Branch B, Branch T, Branch C, and Branch CT with lossless `float16` support-vector packing at rest (`cast_sv_precision`, auto-restored to `float64` on load).

---

### 4.3. `train_model.py` (Master Training & Calibration Pipeline)
Trains all 5 specialist branches sequentially using strictly Training-Set-isolated partitions:
- **Branch A (5-Class):** Base images + mild affine/scale/color-cast jitter (`9,697` samples; Calibrated RBF SVM Weight=2 + Balanced LR Weight=1).
- **Branch B (5-Class):** Base images + 16-mode balanced physical stress & occlusion augmentations (`13,560` samples; Calibrated RBF SVM Weight=1 + Balanced LR Weight=1).
- **Branch T (5-Class):** Semantic + occlusion + `PCA(96)` HOG features trained on the Branch B stress partition (`0.70 * HistGB + 0.30 * ExtraTrees`).
- **Branch C (Binary 20 vs 30):** `7,615` samples (`3,360` Class 0 vs `4,255` Class 1) with boosted local high-pass weights (`G20/G21` boost `1.3`).
- **Branch CT (Binary 20 vs 30):** `HistGradientBoostingClassifier` on stroke geometry + `PCA(80)` fine HOG.
- Exports [`model3/model3.joblib`](model3/model3.joblib) with `float16` SV rest compression and `compress=("lzma", 6)` (**79.56 MB**).

---

### 4.4. `predict.py` (Official Submission CLI Contract)
Strictly implements the official autograder execution contract (Section 5.3):
- Command: `python predict.py --input-dir <dir> --output-csv <csv>`
- Filters files case-insensitively for `.png`, sorts deterministically, extracts 7,876-D features, and handles corrupt images gracefully via fallback Class 1 (`Speed 30`).

---

### 4.5. `augment_dataset.py` (16-Mode Dual-Regime Augmentation Generator)
Generates two strictly Training-Set-isolated augmentation pools:
1. **Mild Variation Pool (`2,737` samples):** Subtle $\pm 4.5^\circ$ rotations, tight/loose crop scale jitter, color temperature casts, and mild camera blur.
2. **16-Mode Physical Stress Pool (`6,600` samples; Class 0 oversampled 10×):** Perspective tilts ($18^\circ$–$30^\circ$), foliage + twigs, foliage + directional motion blur, concrete walls/poles, top/bottom/left/right half-barriers, gray/white/black/red center boxes & jagged polygon shards, dual quadrant cutouts, diagonal barrier slashes, multi-hue spray graffiti & stickers, severe dark dusk underexposure, backlight solar flare, central headlight bloom & bokeh circles, rain streaks, fog/snow slush, highway mud grime, motion blur + chromatic ISO noise, salt-and-pepper + horizontal scanlines, and $16\times 16$/$20\times 20$ low-res pixelation.

---

### 4.6. `cache_dataset.py` & `evaluate_cv.py`
- **`cache_dataset.py`:** Parallelized feature extractor using single-threaded per-worker OpenCV (`cv2.setNumThreads(1)`) caching `6,960 x 7,876` training features.
- **`evaluate_cv.py`:** Leak-free 5-fold `StratifiedGroupKFold` evaluator over the 232 physical road tracks.

---

### 4.7. `EDA/` (Exploratory Data Analysis)
Standalone analysis script `EDA.py` and diagnostic charts covering class imbalance, aspect ratio, HSV separation, blur/brightness spread, and `20 vs 30` glyph differences.

---

## 5. Multi-Branch Decision Logic & Math

```text
                       ┌────────────────────────────────────────────────────────┐
                       │               CANONICAL 7,876-D FEATURE VECTOR         │
                       └───────────┬────────────────────────────────┬───────────┘
                                   │                                │
                    [Primary 3,998 Dimensions]             [View C 3,878 Dims]
                                   │                                │
              ┌────────────────────┼────────────────────┐           │
              ▼                    ▼                    ▼           │
     ┌────────────────┐   ┌────────────────┐   ┌────────────────┐   │
     │    BRANCH A    │   │    BRANCH B    │   │    BRANCH T    │   │
     │ Digit / Scale  │   │ Weather/Stress │   │  HistGB + ET   │   │
     │ (w = 0.15)     │   │ (w = 0.55)     │   │ (w = 0.30)     │   │
     └────────┬───────┘   └────────┬───────┘   └────────┬───────┘   │
              └────────────────────┼────────────────────┘           │
                                   ▼                                │
                        Stage 1 Probability Fusion                  │
                           P_primary(c | x) [5 classes]             │
                                   │                                │
                       Is winning class 0 or 1?                     │
                                   │                                │
                        ┌──────────┴──────────┐                     │
                    NO (2, 3, 4)           YES (0 or 1)             │
                        │                     │                     │
                        ▼                     └──────────┬──────────┴──────────┐
                  [FINAL OUTPUT]                         ▼                     ▼
             No Trucks / Priority /              ┌───────────────┐     ┌───────────────┐
                  Go Straight                    │ BRANCH C (SVM)│     │ BRANCH CT(HGB)│
                                                 │  (w = 0.85)   │     │  (w = 0.15)   │
                                                 └───────┬───────┘     └───────┬───────┘
                                                         └──────────┬──────────┘
                                                                    ▼
                                                             [FINAL OUTPUT]
                                                           Speed 20 / Speed 30
```

### Mathematical Decision Flow:
1. **Stage 1 Multi-Modal Consensus:**
   $$P_{\text{svm}}(c) = w_c \cdot P_A(c) + (1 - w_c) \cdot P_B(c), \quad w_c = 0.2143$$
   $$P_{\text{primary}}(c) = \text{Normalize}\Big(0.70 \cdot P_{\text{svm}}(c) + 0.30 \cdot P_T(c)\Big)$$
   This effectively assigns weights $0.15 P_A + 0.55 P_B + 0.30 P_T$.
2. **Stage 2 Binary Speed Refinement (`c* in {0, 1}`):**
   $$P_{\text{spec}}(\text{Speed 20}) = 0.85 \cdot P_C(0) + 0.15 \cdot P_{CT}(0)$$
   $$P_{\text{mix}}(0) = \alpha \cdot P_{\text{spec}}(0) + (1 - \alpha) \cdot \frac{P_{\text{primary}}(0)}{P_{\text{primary}}(0) + P_{\text{primary}}(1)}, \quad \alpha = 0.65$$
   Calibrated around decision threshold $\theta = 0.42$:
   $$P_{\text{calibrated}}(0) = \begin{cases} 0.50 + 0.50 \cdot \frac{P_{\text{mix}} - \theta}{1.0 - \theta} & \text{if } P_{\text{mix}} \ge \theta \\ 0.50 \cdot \frac{P_{\text{mix}}}{\theta} & \text{if } P_{\text{mix}} < \theta \end{cases}$$

---

## 6. How to Run

```bash
# 1. Official Autograder Prediction CLI
python predict.py --input-dir "path/to/test_images" --output-csv predictions.csv

# 2. Standalone Model 3 Module Predictor
python -m model3.predict --input-dir "path/to/test_images" --output-csv predictions.csv

# 3. Retrain Model 3 from Scratch (automatically rebuilds caches & packs <80 MB bundle)
python train_model.py

# 4. Run Leak-Free 5-Fold Stratified Group Cross-Validation
python evaluate_cv.py

# 5. Run Exploratory Data Analysis (EDA)
python EDA/EDA.py
```
