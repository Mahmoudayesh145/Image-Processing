# Exploratory Data Analysis (EDA) & Oral Defense Master Report
**Course:** Computer Engineering — Image Processing (Traffic Sign Recognition)  
**Dataset:** 6,960 PNG Images across 5 Classes  
**Output Figures Directory:** `eda_output/`

---

## Executive Summary & Dataset Health Check

* **Total Valid Images:** 6,960 PNG images.
* **Corrupted Files:** 0 (100% of files read successfully with `cv2.imdecode`).
* **Exact Hash Duplicates:** 0 (Every image is a distinct frame/acquisition).
* **Format:** 100% PNG (complies with autograder Section 5.5 input filter).

---

## Image 1: Class Distribution & The 10.57:1 Imbalance
*Visual Artifact:* `01_class_distribution.png`

```
      Count ▲
      2,220 │                 [Class 1: 31.9%]
      2,010 │                 │        [Class 2: 28.9%]
      1,320 │                 │        │        [Class 3: 19.0%]
      1,200 │                 │        │        │        [Class 4: 17.2%]
        210 │  [Class 0: 3.0%]│        │        │        │
          0 └──┴──────────────┴────────┴────────┴────────┴────────►
            Class 0         Class 1  Class 2  Class 3  Class 4
            (Speed 20)      (Speed 30)(Truck) (Cross)  (Straight)
```

### 1. What the Data Shows
| Class Label | Sign Name | Image Count | Percentage | Imbalance Status |
| :---: | :--- | :---: | :---: | :--- |
| **0** | **Speed Limit 20** | **210** | **3.02%** | **Severe Minority (High Risk)** |
| **1** | Speed Limit 30 | **2,220** | **31.90%** | Dominant Majority |
| **2** | No Heavy Trucks | **2,010** | **28.88%** | Large Class |
| **3** | Priority at Intersection | **1,320** | **18.97%** | Balanced Class |
| **4** | Go Straight | **1,200** | **17.24%** | Balanced Class |

* **Imbalance Ratio:** `Max / Min = 2,220 / 210 = 10.57 to 1` between Class 1 and Class 0.

### 2. The Danger (What Happens if Ignored)
* **The "Lazy Majority" Trap:** Because Class 0 and Class 1 share the exact same red circular rim and white base, an unweighted classifier discovers a shortcut: predicting "Class 1" on all speed limit signs yields over 91% accuracy on those two classes combined!
* **Collapse of Class 0 Recall:** The decision boundary shifts into Class 0's territory, causing almost all "Speed 20" signs to be misclassified as "Speed 30".
* **Autograder Metric Penalty:** The competition is ranked on **Weighted F1-score**. Dropping precision and recall on Class 0 drags down the overall score by 5-10%, severely hurting competition rank.

### 3. How We Solve It in the Pipeline
1. **Cost-Sensitive Learning (`class_weight='balanced'`):** In LinearSVC/SVM, the loss penalty for misclassifying a sample is scaled inversely proportional to class frequency:
   `Weight_class = Total_Samples / (5 * Class_Samples)`
   This forces the loss function to penalize a mistake on Class 0 **10.57 times more heavily** than on Class 1.
2. **Stratified K-Fold Cross-Validation:** Using `StratifiedKFold(n_splits=5)` guarantees that every fold contains exactly 3.02% of Class 0, preventing empty validation folds.
3. **Classical Data Augmentation:** Synthesizing slight rotations (+-5, +-10 deg) and brightness scaling on Class 0 expands its training pool.

---
### 🎓 If the Professor Asks:
> **Question:** *"Your dataset has a 10.57 to 1 imbalance between Class 1 and Class 0. Why didn't you just use standard accuracy, and what happens to an unweighted classifier?"*
>
> **Model Answer:**  
> *"Standard accuracy is deceptive under heavy class imbalance. If an unweighted classifier simply predicts Class 1 for all speed limit signs, it achieves over 91% accuracy on those two classes while completely failing to detect Speed 20 (near 0% Recall). That is why we evaluated using Weighted F1-Score as required by the autograder, and applied Cost-Sensitive Learning using `class_weight='balanced'` in our SVM. This penalizes mistakes on Class 0 inversely proportional to its frequency—effectively multiplying the loss on Class 0 errors by 10.57x."*

---

## Image 2: Resolution & Aspect Ratio Distribution
*Visual Artifact:* `02_resolution_and_aspect_ratio.png`

```
      RESOLUTION (Width & Height)                ASPECT RATIO (Width / Height)
      
   Frequency ▲                                Frequency ▲
             │        ┌───┐                             │         ┌───┐
             │      ┌─┤   ├─┐                           │         │   │  ◄── Sharp spike at 1.0!
             │    ┌─┤ │   │ ├─┐                         │         │   │      (Near-perfect square)
             └────┴─┴─┴───┴─┴─┴────► Pixels             └─────────┴───┴─────────► Ratio
                  25px 44px    216px                             1.0
                      (Median)
```

### 1. What the Data Shows
* **Width:** Min = 25 px, Max = 216 px, Median = 44 px.
* **Height:** Min = 25 px, Max = 203 px, Median = 44 px.
* **Aspect Ratio (Width / Height):** Mean = 1.007, Standard Deviation = 0.065. Over 98% of images lie between 0.90 and 1.10.

### 2. The Danger (What Happens if Ignored)
* **Classical ML Requirement:** Classifiers like SVM require a fixed-length feature vector. Raw images of different sizes produce different numbers of HOG cells and cannot be processed.
* **The Tiny Glyph Problem:** In a 25x25 image, the outer red border takes ~4 pixels on each side, leaving an inner white area of ~17x17 pixels. The digit "2" or "3" is **only ~8 pixels tall**. Reckless downsampling destroys the stroke connectivity.

### 3. How We Solve It in the Pipeline
1. **Canonical Resizing to 48 x 48 Pixels:**
   * **Why 48?** It is close to the median resolution (44px), avoiding over-stretching small images or over-compressing large ones.
   * **Clean Grid Division:** 48 is cleanly divisible by standard HOG cell sizes:
     `48 / 8 = exactly 6 cells across (zero remainder)`
     `48 / 16 = exactly 3 blocks across`
     No pixels are chopped off, and OpenCV HOGDescriptor runs without assertion errors.
2. **Resampling Interpolation (`cv2.INTER_AREA`):** When downscaling from 200px to 48px, area-based interpolation acts as a low-pass filter, preventing aliasing and jagged edges.
3. **Aspect-Ratio Guard:** If an unusual test image has an aspect ratio outside 0.8 to 1.25, the pipeline applies symmetric letterboxing (black padding) to square the image before resizing.

---
### 🎓 If the Professor Asks:
> **Question 1:** *"Why did you choose 48x48 instead of 32x32 or 64x64, and why didn't you pad all images with black borders before resizing?"*
>
> **Model Answer:**  
> *"We chose 48x48 because our EDA showed the median resolution is 44x44. Resizing to 32x32 would over-compress small 25x25 images where digits are already only 8 pixels tall, while 64x64 would create empty interpolated pixels without adding real information. Furthermore, 48 divides cleanly by standard 8x8 HOG cells with zero remainder (48 / 8 = 6 cells). We did not add black padding to all images because our aspect ratio analysis proved the dataset is already 98% square (mean 1.007). However, our pipeline includes an aspect-ratio guard: if any test image has a ratio outside 0.8 to 1.25, it applies symmetric letterbox padding automatically."*

> **Question 2:** *"What happens if our test set has a rectangular image with aspect ratio 0.5 or 2.0?"*
>
> **Model Answer:**  
> *"Our EDA showed the training set was 98% square (0.9 to 1.1). However, to make our autograder pipeline bulletproof against test set outliers, we added an aspect-ratio guard: if an image falls outside the 0.8 - 1.25 range, we apply symmetric letterbox padding before resizing so the sign geometry is never distorted."*

---

## Image 3: 25-Sample Inspection Grids (Real Acquisition Defects)
*Visual Artifacts:* `03_sample_grid_class_0.png` through `03_sample_grid_class_4.png`

```
 ┌─────────┬─────────┬─────────┬─────────┬─────────┐
 │ Glare / │ Deep    │ Motion  │ Angled  │ Weather │  ◄── Real images are NOT clean!
 │ Washed  │ Shadow  │ Blur    │ Crop    │ Worn    │      Each class contains 25
 └─────────┴─────────┴─────────┴─────────┴─────────┘      random defect samples.
```

### 1. What the Data Shows
* 25 random samples per class displaying realistic real-world acquisition defects:
  1. **Sun Glare & Overexposure:** White highlights wash out the red circular borders and fade numbers.
  2. **Deep Shadows & Underexposure:** Signs captured at dusk, under bridges, or backlit where intensities drop near zero.
  3. **Motion Blur & Low Resolution:** Soft edge transitions where digits blend into the white background.
  4. **Angular / Perspective Skew:** Slight vehicle tilt causing non-frontal viewing angles.

### 2. How We Solve It in the Pipeline
* **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Operating on local 4x4 tiles restores local contrast in shadowed and glared regions without burning bright highlights.
* **Gaussian Smoothing (sigma = 0.8, 3x3 kernel):** Suppresses high-frequency camera sensor grain before gradient computation, preventing spurious edge detections.

---
### 🎓 If the Professor Asks:
> **Question:** *"Looking at your sample grids, what was the most dominant real-world defect, and why did you choose CLAHE over standard global Histogram Equalization?"*
>
> **Model Answer:**  
> *"The most severe defect was uneven illumination—extreme glare washing out borders and deep shadows hiding the inner glyphs. We chose CLAHE over standard global Histogram Equalization because global HE uses a single transformation curve across the whole image, which over-amplifies background noise and burns already-bright glare into solid white. CLAHE computes equalization locally over small contextual tiles (4x4) and clips the histogram slope at a threshold (clipLimit=2.0) to prevent noise amplification while restoring contrast precisely where the digits sit."*

---

## Image 4: Canonical Average (Prototype) Images
*Visual Artifact:* `04_average_images_per_class.png`

```
  Class 0 (20)      Class 1 (30)      Class 2 (Truck)   Class 3 (Cross)   Class 4 (Arrow)
  ┌──────────┐      ┌──────────┐      ┌──────────┐      ┌──────────┐      ┌──────────┐
  │  (  ░  ) │      │  (  ░  ) │      │  (  ░  ) │      │   /▲\    │      │  (  ▲  ) │
  │          │      │          │      │          │      │  / ┼ \   │      │     │    │
  └──────────┘      └──────────┘      └──────────┘      └──────────┘      └──────────┘
  Red rim + blob    Red rim + blob    Red rim + blob     Sharp Triangle    Crisp White
  (Indistinct)      (Indistinct)      (Indistinct)       Red Rim + Cross   Arrow on Blue
```

### 1. What the Data Shows
* Computing mean pixel values across all samples in each class yields the class prototype:
  - **Class 4 (Go Straight):** Produces a **crisp white upward arrow** on a solid blue circular background.
  - **Class 3 (Priority at Intersection):** Produces a **distinct upward red triangle** with a sharp black cross.
  - **Classes 0, 1, 2:** All average into an **identical red circular rim** with a blurry, indistinct gray blob in the center.

### 2. The Deep Engineering Insight
* The sharp arrow in Class 4 proves that the arrow pictogram is spatially consistent and centered across all camera captures.
* The blurry central blob in Classes 0 and 1 proves that **digits shift by a few pixels between frames and vary in stroke thickness**, causing raw pixel values to cancel out.
* **Why Template Matching Fails:** Rigid pixel template matching fails completely on speed signs. We must use **HOG**, which bins gradient directions into spatial cells with overlap, making it naturally invariant to small spatial shifts!

---
### 🎓 If the Professor Asks:
> **Question:** *"Why does the average image for Class 4 have a crisp, sharp arrow, while Classes 0 and 1 average into a blurry gray circle?"*
>
> **Model Answer:**  
> *"Class 4 has an identical geometric symbol that is consistently centered, so pixels reinforce each other across samples. In Classes 0 and 1, the digits '20' and '30' differ in stroke shapes, font kerning, and positional jitter across camera frames, causing pixel-level averages to cancel out into a blurry blob. This proves why rigid template matching or raw pixel classifiers fail on speed limit signs, and justifies using Histogram of Oriented Gradients (HOG) with spatial cell pooling, which accommodates positional jitter while capturing the underlying edge directions."*

---

## Image 5: HSV Color Space Analysis
*Visual Artifact:* `05_hsv_color_analysis.png`

```
      HUE DISTRIBUTION (HSV Space)                 SATURATION BY CLASS
      
   Density ▲                                    Saturation ▲
           │  Classes 0, 1, 2, 3   Class 4                 │
           │  (Red: 0-10 & 170-180)(Blue: 100-130)         │
           │     ┌───┐                ┌───┐                │   [C0] [C1] [C2] [C3]  [C4]
           │   ┌─┤   ├─┐            ┌─┤   ├─┐              │                         ┌──┐
           └───┴─┴───┴─┴────────────┴─┴───┴─┴──► Hue       │    All have high Sat    └──┘
               0      10           100   130               └────────────────────────────►
```

### 1. What the Data Shows
* **Hue Distribution (Left Plot):**
  - **Class 4 (Go Straight):** Peaks sharply in **Blue (Hue 100 to 130)**.
  - **Classes 0, 1, 2, 3:** Cluster around **Red (Hue 0-10 and 170-180)** because Hue is circular and wraps around 180 in OpenCV 8-bit representation.
* **Saturation Distribution (Right Plot):** All classes maintain high saturation on their rims and borders, separating them from asphalt and sky clutter.

### 2. How We Use This in Feature Engineering
* **Color separates Class 4:** A normalized Hue/Saturation histogram isolates Class 4 from all others with near 100% precision.
* **Color CANNOT separate Classes 0, 1, 2, and 3:** All four share red rims and white interiors. Edge orientation and shape features (HOG) are strictly required.

---
### 🎓 If the Professor Asks:
> **Question:** *"Why did you use the HSV color space instead of RGB, and can we classify all 5 classes using color alone?"*
>
> **Model Answer:**  
> *"In RGB space, brightness and chromaticity are intertwined—a red traffic sign under shadow has its R, G, and B values all dropped, making it look dark brown or black. HSV decouples chrominance (Hue and Saturation) from luminance (Value), allowing us to recognize red and blue invariant to shadow or glare. However, color alone cannot solve the project: while an HSV histogram cleanly isolates Class 4 (Blue), Classes 0, 1, 2, and 3 all share identical Red and White signatures. Therefore, color acts as a fast filter for Class 4, but gradient orientation features (HOG) are required to distinguish the remaining classes."*

---

## Image 6: Quantitative Blur & Brightness Distributions
*Visual Artifact:* `06_blur_and_brightness_distributions.png`

```
      BLUR METRIC (Variance of Laplacian)            BRIGHTNESS (Mean Grayscale)
      
   Count ▲                                        Count ▲
         │     ┌───┐                                    │             ┌───┐
         │   ┌─┤   ├─┐                                  │           ┌─┤   ├─┐
         │ ┌─┤ │   │ ├─┐                                │         ┌─┤ │   │ ├─┐
         └─┴─┴─┴───┴─┴─┴───► Log10(Var)                 └─────────┴─┴─┴───┴─┴─┴───► Intensity
           1.5 (Severe blur threshold)                  0 (Dark)   128     255 (Glare)
```

### 1. What the Data Shows
* **Blur Metric (Variance of Laplacian):**
  - Uses the 2nd derivative operator from **Lecture 04**:  
    `Laplacian(I) = d^2 I / dx^2 + d^2 I / dy^2`
  - Sharp edges produce high second-derivative variance.
  - Approximately **15% of images exhibit Laplacian variance < 50**, indicating moderate to severe motion/focus blur.
* **Brightness Distribution:** Mean intensity ranges from **22 (severe shadow/dusk)** to **228 (direct sun glare)**.

### 2. How We Solve It in the Pipeline
* Blurry edges produce weaker first-derivative gradient magnitudes, causing raw gradient voting to be faint.
* We solve this using **L2-Hys Block Normalization** (Lecture 05): local cell vectors are normalized by their Euclidean norm, clipped at 0.2 to suppress glare spikes, and re-normalized. This ensures gradient directions contribute equal relative energy whether the sign is sharp or blurry.

---
### 🎓 If the Professor Asks:
> **Question:** *"How did you mathematically quantify blur, and how did you prevent blurry test images from degrading your HOG features?"*
>
> **Model Answer:**  
> *"We quantified blur using the Variance of the Laplacian operator from Lecture 04. Sharp images produce high second-derivative variance at edge transitions, while blurred images smooth out gradients and yield low variance. Blurry signs produce weaker gradient magnitudes, which would normally cause standard HOG bins to vote weakly. We mitigated this by using HOG L2-Hysteresis block normalization: the local gradient vector is normalized by its L2 norm, clipped at 0.2 to prevent glare dominance, and re-normalized. This ensures gradient directions are captured regardless of whether the sign is sharp or blurry."*

---

## Image 7: The Hard Pair Deep Dive (Class 0 vs Class 1)
*Visual Artifact:* `07_hard_pair_analysis_20_vs_30.png`

```
   Class 0 (Speed 20)      Class 1 (Speed 30)      Absolute Difference Map
   ┌────────────────┐      ┌────────────────┐      ┌──────────────────────┐
   │    (  20  )    │      │    (  30  )    │      │      ░░ ██ ░░        │ ◄── Only the left digit
   └────────────────┘      └────────────────┘      └──────────────────────┘     lights up brightly!
      Zoomed "2":             Zoomed "3":
       Top Curve               Double Rounded Loops
       Diagonal Slash          Open on the Left
       Flat Bottom Bar
```

### 1. What the Data Shows
* Classes 0 and 1 share:
  1. Identical circular shape.
  2. Identical red outer border.
  3. Identical white interior background.
  4. Identical right-hand digit ("0").
* **The Absolute Difference Map proves:** The only pixel differences across the entire sign reside in an **8 x 12 pixel window** on the left digit ("2" vs "3")!

### 2. The Compounding Challenge
* Global features (color, outer contours) treat both signs as identical.
* Class 1 has **2,220 images** while Class 0 has only **210 images** (10.57:1 imbalance). An unweighted model defaults to "30".

### 3. How We Win Here (Feature Engineering Design)
1. **Dual-Stream Feature Extraction:** We compute a global HOG descriptor for overall sign structure, PLUS an **inner-crop ROI extractor** targeting the central 60% box where the digits reside.
2. **Balanced Weights:** Setting `class_weight='balanced'` in LinearSVC penalizes a missed "2" with 10.5x higher cost than a missed "3".

---
### 🎓 If the Professor Asks:
> **Question:** *"What was the single most difficult pair of classes to separate in this dataset, and what specific engineering choice did you make to separate them?"*
>
> **Model Answer:**  
> *"Class 0 (Speed 20) vs Class 1 (Speed 30) is the hardest pair. They share identical outer red rims, white backgrounds, and an identical right digit '0'. The difference map proves that discriminative pixels are restricted entirely to the left digit ('2' vs '3'), which occupies only an 8x12 pixel patch in low-resolution samples. Compounding this is the 10.57:1 sample deficit against Class 0. To solve this, we implemented a dual-stream feature representation: a global HOG descriptor for general sign geometry, combined with an inner-crop ROI extractor focusing on the central 60% region where the digit glyph resides, trained with cost-sensitive balanced class weights in our SVM."*

---

## Quick Reference Summary for Oral Defense

| Topic | Key Finding | Engineering Action Taken |
| :--- | :--- | :--- |
| **Class Imbalance** | 10.57:1 (Class 1 vs 0) | `class_weight='balanced'` + Stratified K-Fold |
| **Resolution** | Min 25px, Max 216px, Median 44px | Resize to 48x48 via `cv2.INTER_AREA` (48 / 8 = 6 HOG cells) |
| **Aspect Ratio** | Mean 1.007 (98% square) | Direct square resize + aspect-ratio guard (>1.25 or <0.8 padded) |
| **Illumination** | Brightness spans 22 to 228 | CLAHE (clipLimit=2.0) on luminance channel |
| **Sensor Noise** | Grain in dark captures | Gaussian smoothing (sigma=0.8, 3x3 kernel) |
| **Color Spaces** | Class 4 is Blue (Hue 100-130) | HSV color histogram (Hue + Saturation) |
| **Hard Pair** | "20" vs "30" differ only in left digit | Dual-stream: Global HOG + Central 60% Inner-ROI HOG |
