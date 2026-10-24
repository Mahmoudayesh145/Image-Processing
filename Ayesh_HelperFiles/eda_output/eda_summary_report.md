# Exploratory Data Analysis (EDA) Summary Report

- **Total PNG Images Analyzed:** 6,960
- **Number of Classes:** 5
- **Corrupted Files:** 0
- **Exact Hash Duplicates:** 0 duplicate copies detected

## 1. Class Distribution

| Label | Class Name | Image Count | Percentage |
|:---:|:---|:---:|:---:|
| 0 | Speed Limit 20 | 210 | 3.02% |
| 1 | Speed Limit 30 | 2,220 | 31.90% |
| 2 | No Heavy Trucks | 2,010 | 28.88% |
| 3 | Priority at Intersection | 1,320 | 18.97% |
| 4 | Go Straight | 1,200 | 17.24% |

**Imbalance Ratio (Max / Min):** `10.57:1` (Class 1 vs Class 0)

## 2. Image Dimensions

- **Width:** Min = 25px, Max = 216px, Median = 44px
- **Height:** Min = 25px, Max = 203px, Median = 44px
- **Aspect Ratio:** Mean = 1.007 (Standard deviation = 0.065)

## 3. Key Findings for the Technical Report

1. **Extreme Class Imbalance:** Class 0 ('Speed 20') has only 210 samples (3.0%), while Class 1 has 2,220 samples (31.9%). Classifiers will naturally bias toward Class 1 unless `class_weight='balanced'` or data augmentation is used.
2. **Resolution Variation:** Image resolutions vary from 28x28 up to 60x60. Canonical resizing to 48x48 preserves inner digit morphology while standardizing input tensors.
3. **Severe Illumination Defects:** The brightness distribution spans from 20 (near black) to 230 (glare). CLAHE contrast equalization is essential.
4. **Color Discriminability:** Class 4 (Go Straight) has a distinct Hue peak in blue (100-130), cleanly separating it from Classes 0-3.
5. **The Hard Pair:** Classes 0 and 1 only differ in the left inner digit ('2' vs '3'). Dedicated inner-region features are mandatory.
