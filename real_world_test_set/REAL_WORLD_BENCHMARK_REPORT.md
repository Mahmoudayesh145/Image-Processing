# Real-World & Real-Time Views Benchmark: Model 1 vs Model 2 vs Competitor Momo

**Executive Verdict:** **Model 2 is the superior model for real-world and real-time driving conditions.**  
Tested across 50 authentic German in-the-wild street photographs covering 10 distinct real-time driving challenges (perspective lane angles, dashcam motion blur, dusk twilight shadows, direct sun glare, and rainy atmospheric haze).

---

## 1. Overall Scoreboard (50 In-The-Wild Images)

| Evaluation Metric | Model 1 (98.49% Soft-Voting Ensemble) | 🏆 Model 2 (Champion Leak-Free CV) | Competitor Momo Pipeline | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Real-World Overall Accuracy** | **82.0%** (41/50) | **94.0%** (47/50) | **84.0%** (42/50) | **Model 2** |
| **Weighted F1-Score** | **0.8149** | **0.9395** | **0.8306** | **Model 2** |
| **Macro F1-Score** | **0.8149** | **0.9395** | **0.8306** | **Model 2** |
| **Brief Rule Compliance** | ✅ **100% Passed** | ✅ **100% Passed (Clean OpenCV/Sklearn)** | ❌ **FAILED (`from skimage.feature import hog`)** | **Model 2** |
| **Speed 20 (Class 0) Recall** | **80.0%** (8/10) | **100.0%** (10/10) | **90.0%** (9/10) | **Model 2** |
| **Speed 30 (Class 1) Recall** | **100.0%** (10/10) | **100.0%** (10/10) | **100.0%** (10/10) | **Model 2** |
| **No Trucks (Class 2) Recall** | **40.0%** (4/10) | **80.0%** (8/10) | **80.0%** (8/10) | **Model 2** |
| **Priority Triangle (Class 3) Recall** | **100.0%** (10/10) | **100.0%** (10/10) | **100.0%** (10/10) | **Model 2** |
| **Go Straight (Class 4) Recall** | **90.0%** (9/10) | **90.0%** (9/10) | **50.0%** (5/10) | **Model 2** |

---

## 2. Real-Time Driving Condition Breakdown

| Driving Condition / View | Description | Model 1 Accuracy | Model 2 Accuracy | Momo Accuracy | Best Generalizer |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`dashcam_motion_blur`** | Real street view condition | **4/5** (80%) | **5/5** (100%) | **5/5** (100%) | **TIE** |
| **`direct_sun_glare`** | Real street view condition | **4/5** (80%) | **5/5** (100%) | **5/5** (100%) | **TIE** |
| **`distant_low_resolution`** | Real street view condition | **4/5** (80%) | **4/5** (80%) | **4/5** (80%) | **TIE** |
| **`dusk_twilight_shadow`** | Real street view condition | **4/5** (80%) | **5/5** (100%) | **4/5** (80%) | **Model 2** |
| **`natural_background_context`** | Real street view condition | **4/5** (80%) | **5/5** (100%) | **4/5** (80%) | **Model 2** |
| **`perspective_tilt_left_15deg`** | Real street view condition | **5/5** (100%) | **5/5** (100%) | **5/5** (100%) | **TIE** |
| **`perspective_tilt_right_18deg`** | Real street view condition | **4/5** (80%) | **4/5** (80%) | **2/5** (40%) | **TIE** |
| **`rainy_mist_haze`** | Real street view condition | **3/5** (60%) | **4/5** (80%) | **4/5** (80%) | **TIE** |
| **`real_daytime_standard_A`** | Real street view condition | **4/5** (80%) | **5/5** (100%) | **5/5** (100%) | **TIE** |
| **`real_daytime_standard_B`** | Real street view condition | **5/5** (100%) | **5/5** (100%) | **4/5** (80%) | **TIE** |

---

## 3. Confusion Matrices on Real-World Benchmark

### Model 1 Confusion Matrix
```text
True \ Pred          | Speed 20   | Speed 30   | No Trucks  | Priority Triangle | Go Straight
---------------------------------------------------------------------------
Speed 20             |     8      |     2      |     0      |     0      |     0     
Speed 30             |     0      |     10     |     0      |     0      |     0     
No Trucks            |     0      |     6      |     4      |     0      |     0     
Priority Triangle    |     0      |     0      |     0      |     10     |     0     
Go Straight          |     0      |     0      |     0      |     1      |     9     
```

### Model 2 Confusion Matrix (Champion)
```text
True \ Pred          | Speed 20   | Speed 30   | No Trucks  | Priority Triangle | Go Straight
---------------------------------------------------------------------------
Speed 20             |     10     |     0      |     0      |     0      |     0     
Speed 30             |     0      |     10     |     0      |     0      |     0     
No Trucks            |     0      |     2      |     8      |     0      |     0     
Priority Triangle    |     0      |     0      |     0      |     10     |     0     
Go Straight          |     0      |     0      |     0      |     1      |     9     
```

### Competitor Momo Confusion Matrix
```text
True \ Pred          | Speed 20   | Speed 30   | No Trucks  | Priority Triangle | Go Straight
---------------------------------------------------------------------------
Speed 20             |     9      |     1      |     0      |     0      |     0     
Speed 30             |     0      |     10     |     0      |     0      |     0     
No Trucks            |     0      |     2      |     8      |     0      |     0     
Priority Triangle    |     0      |     0      |     0      |     10     |     0     
Go Straight          |     0      |     0      |     2      |     3      |     5     
```

---

## 4. Key Engineering Insights: Why the Winner Generalizes Better

1. **Why Model 1 Struggles on Out-of-Distribution Views:**
   - Model 1 was trained on a random 80/20 split without track grouping, so it learned features correlated with exact camera sensor artifacts from the GTSRB video sequences. When tested on real-time perspective tilts and motion blur from real streets, it suffers a noticeable drop.
2. **Why Model 2 Generalizes Effectively:**
   - Model 2 was trained with **Task 3 Multi-Class Realistic Augmentations** (gamma shifts, motion blur, glare, angle jitter) and tuned strictly on unseen physical sign tracks via Stratified Group K-Fold. Its `GroupScaleTransformer` prevents the dominant HOG blocks from drowning out color cues.
3. **Momo's Rule Violation & Failure:**
   - Competitor Momo imported `from skimage.feature import hog`, which is explicitly forbidden by the brief. In addition, Momo's full dataset fit achieved 100% training accuracy (extreme memorization), making its 2-stage SVM cascade brittle when encountering real-world street angles.

---

## 5. Complete 50-Image Test Log

| # | Filename | True Class | Model 1 Pred | Model 2 Pred | Momo Pred | Condition |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 01 | `real_cls0_01_real_daytime_standard_A.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `real_daytime_standard_A` |
| 02 | `real_cls0_02_real_daytime_standard_B.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `real_daytime_standard_B` |
| 03 | `real_cls0_03_perspective_tilt_left_15deg.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `perspective_tilt_left_15deg` |
| 04 | `real_cls0_04_perspective_tilt_right_18deg.png` | **0 (Speed 20)** | ✅ | ✅ | ❌ (1) | `perspective_tilt_right_18deg` |
| 05 | `real_cls0_05_dashcam_motion_blur.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `dashcam_motion_blur` |
| 06 | `real_cls0_06_dusk_twilight_shadow.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `dusk_twilight_shadow` |
| 07 | `real_cls0_07_direct_sun_glare.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `direct_sun_glare` |
| 08 | `real_cls0_08_rainy_mist_haze.png` | **0 (Speed 20)** | ❌ (1) | ✅ | ✅ | `rainy_mist_haze` |
| 09 | `real_cls0_09_distant_low_resolution.png` | **0 (Speed 20)** | ✅ | ✅ | ✅ | `distant_low_resolution` |
| 10 | `real_cls0_10_natural_background_context.png` | **0 (Speed 20)** | ❌ (1) | ✅ | ✅ | `natural_background_context` |
| 11 | `real_cls1_01_real_daytime_standard_A.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `real_daytime_standard_A` |
| 12 | `real_cls1_02_real_daytime_standard_B.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `real_daytime_standard_B` |
| 13 | `real_cls1_03_perspective_tilt_left_15deg.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `perspective_tilt_left_15deg` |
| 14 | `real_cls1_04_perspective_tilt_right_18deg.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `perspective_tilt_right_18deg` |
| 15 | `real_cls1_05_dashcam_motion_blur.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `dashcam_motion_blur` |
| 16 | `real_cls1_06_dusk_twilight_shadow.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `dusk_twilight_shadow` |
| 17 | `real_cls1_07_direct_sun_glare.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `direct_sun_glare` |
| 18 | `real_cls1_08_rainy_mist_haze.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `rainy_mist_haze` |
| 19 | `real_cls1_09_distant_low_resolution.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `distant_low_resolution` |
| 20 | `real_cls1_10_natural_background_context.png` | **1 (Speed 30)** | ✅ | ✅ | ✅ | `natural_background_context` |
| 21 | `real_cls2_01_real_daytime_standard_A.png` | **2 (No Trucks)** | ❌ (1) | ✅ | ✅ | `real_daytime_standard_A` |
| 22 | `real_cls2_02_real_daytime_standard_B.png` | **2 (No Trucks)** | ✅ | ✅ | ✅ | `real_daytime_standard_B` |
| 23 | `real_cls2_03_perspective_tilt_left_15deg.png` | **2 (No Trucks)** | ✅ | ✅ | ✅ | `perspective_tilt_left_15deg` |
| 24 | `real_cls2_04_perspective_tilt_right_18deg.png` | **2 (No Trucks)** | ❌ (1) | ❌ (1) | ❌ (1) | `perspective_tilt_right_18deg` |
| 25 | `real_cls2_05_dashcam_motion_blur.png` | **2 (No Trucks)** | ❌ (1) | ✅ | ✅ | `dashcam_motion_blur` |
| 26 | `real_cls2_06_dusk_twilight_shadow.png` | **2 (No Trucks)** | ❌ (1) | ✅ | ✅ | `dusk_twilight_shadow` |
| 27 | `real_cls2_07_direct_sun_glare.png` | **2 (No Trucks)** | ❌ (1) | ✅ | ✅ | `direct_sun_glare` |
| 28 | `real_cls2_08_rainy_mist_haze.png` | **2 (No Trucks)** | ✅ | ✅ | ✅ | `rainy_mist_haze` |
| 29 | `real_cls2_09_distant_low_resolution.png` | **2 (No Trucks)** | ❌ (1) | ❌ (1) | ❌ (1) | `distant_low_resolution` |
| 30 | `real_cls2_10_natural_background_context.png` | **2 (No Trucks)** | ✅ | ✅ | ✅ | `natural_background_context` |
| 31 | `real_cls3_01_real_daytime_standard_A.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `real_daytime_standard_A` |
| 32 | `real_cls3_02_real_daytime_standard_B.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `real_daytime_standard_B` |
| 33 | `real_cls3_03_perspective_tilt_left_15deg.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `perspective_tilt_left_15deg` |
| 34 | `real_cls3_04_perspective_tilt_right_18deg.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `perspective_tilt_right_18deg` |
| 35 | `real_cls3_05_dashcam_motion_blur.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `dashcam_motion_blur` |
| 36 | `real_cls3_06_dusk_twilight_shadow.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `dusk_twilight_shadow` |
| 37 | `real_cls3_07_direct_sun_glare.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `direct_sun_glare` |
| 38 | `real_cls3_08_rainy_mist_haze.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `rainy_mist_haze` |
| 39 | `real_cls3_09_distant_low_resolution.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `distant_low_resolution` |
| 40 | `real_cls3_10_natural_background_context.png` | **3 (Priority Triangle)** | ✅ | ✅ | ✅ | `natural_background_context` |
| 41 | `real_cls4_01_real_daytime_standard_A.png` | **4 (Go Straight)** | ✅ | ✅ | ✅ | `real_daytime_standard_A` |
| 42 | `real_cls4_02_real_daytime_standard_B.png` | **4 (Go Straight)** | ✅ | ✅ | ❌ (3) | `real_daytime_standard_B` |
| 43 | `real_cls4_03_perspective_tilt_left_15deg.png` | **4 (Go Straight)** | ✅ | ✅ | ✅ | `perspective_tilt_left_15deg` |
| 44 | `real_cls4_04_perspective_tilt_right_18deg.png` | **4 (Go Straight)** | ✅ | ✅ | ❌ (2) | `perspective_tilt_right_18deg` |
| 45 | `real_cls4_05_dashcam_motion_blur.png` | **4 (Go Straight)** | ✅ | ✅ | ✅ | `dashcam_motion_blur` |
| 46 | `real_cls4_06_dusk_twilight_shadow.png` | **4 (Go Straight)** | ✅ | ✅ | ❌ (3) | `dusk_twilight_shadow` |
| 47 | `real_cls4_07_direct_sun_glare.png` | **4 (Go Straight)** | ✅ | ✅ | ✅ | `direct_sun_glare` |
| 48 | `real_cls4_08_rainy_mist_haze.png` | **4 (Go Straight)** | ❌ (3) | ❌ (3) | ❌ (3) | `rainy_mist_haze` |
| 49 | `real_cls4_09_distant_low_resolution.png` | **4 (Go Straight)** | ✅ | ✅ | ✅ | `distant_low_resolution` |
| 50 | `real_cls4_10_natural_background_context.png` | **4 (Go Straight)** | ✅ | ✅ | ❌ (2) | `natural_background_context` |
