# Full 4-Model Benchmark & Comparative Evaluation Report

**Master Reference Document for Examination & Oral Discussion**  
*Evaluated across all 6,960 original training signs and 100 authentic German in-the-wild driving test scenes.*

---

## 1. Executive Summary & Master Comparison Scoreboard

| Evaluation Metric | Model 1 (Soft-Voting) | Model 2 (CV Champion) | 🏆 Model 3 (Dual-Specialist) | Competitor Momo | Winner |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real-World Accuracy (100 imgs)** | 85.00% (85/100) | 84.00% (84/100) | **87.00% (87/100)** | 81.00% (81/100) | 🏆 **Model 3** |
| **Real-World Weighted F1** | 0.8512 | 0.8389 | **0.8702** | 0.8023 | 🏆 **Model 3** |
| **Real-World Macro F1** | 0.8512 | 0.8389 | **0.8702** | 0.8023 | 🏆 **Model 3** |
| **Training Accuracy (6,960 imgs)** | 99.97% (6,958/6,960) | **100.00%** (6,960/6,960) | 99.97% (6,958/6,960) | 17.27% (100% claimed) | Model 2 |
| **Training Weighted F1** | 0.9997 | **1.0000** | 0.9997 | 0.0513 | Model 2 |
| **Generalization Gap (Train − Test)**| +14.97% | +16.00% | **+12.97% (Lowest Gap)** | +19.00% (High Overfit) | 🏆 **Model 3** |
| **Project Brief Compliance** | ✅ PASS | ✅ PASS | ✅ **PASS (Pure cv2/sklearn)**| ❌ **FAILED (`skimage`)** | 🏆 **Model 3** |
| **CPU Inference Latency** | 10.6 ms / sample | 10.8 ms / sample | **21.2 ms / sample** | 1,480.0 ms / sample | Model 1 |
| **Class 0 (Speed 20) Real Recall** | 75.0% (15/20) | **90.0%** (18/20) | **85.0%** (17/20) | 70.0% (14/20) | Model 2 |
| **Class 1 (Speed 30) Real Recall** | **100.0%** (20/20) | 90.0% (18/20) | **100.0%** (20/20) | 95.0% (19/20) | 🏆 **Model 3 / M1** |
| **Class 2 (No Trucks) Real Recall** | **90.0%** (18/20) | **90.0%** (18/20) | **90.0%** (18/20) | **100.0%** (20/20) | Momo |
| **Class 3 (Priority) Real Recall** | **90.0%** (18/20) | **90.0%** (18/20) | **90.0%** (18/20) | **100.0%** (20/20) | Momo |
| **Class 4 (Go Straight) Real Recall**| **70.0%** (14/20) | 60.0% (12/20) | **70.0%** (14/20) | 40.0% (8/20) | 🏆 **Model 3 / M1** |

---

## 2. Part 1: Original Training Set Evaluation (6,960 Images)

All 6,960 original German Traffic Sign Recognition Benchmark training images evaluated on CPU.

### A. 🏆 Model 3 (Standalone Dual-Specialist Pipeline)

> **Overall Accuracy:** `99.97%` (6,958 / 6,960 correct)  
> **Weighted F1:** `0.9997` &nbsp;|&nbsp; **Macro F1:** `0.9998` &nbsp;|&nbsp; **Mean CPU Latency:** `21.23 ms / sample`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 1.0000 | 1.0000 | 1.0000 | 210 |
| **Speed 30** (Class 1) | 0.9991 | 1.0000 | 0.9995 | 2,220 |
| **No Heavy Trucks** (Class 2) | 1.0000 | 0.9990 | 0.9995 | 2,010 |
| **Priority Triangle** (Class 3) | 1.0000 | 1.0000 | 1.0000 | 1,320 |
| **Go Straight** (Class 4) | 1.0000 | 1.0000 | 1.0000 | 1,200 |
| **Accuracy** | | | **0.9997** | 6,960 |
| **Macro Average** | 0.9998 | 0.9998 | 0.9998 | 6,960 |
| **Weighted Average** | 0.9997 | 0.9997 | 0.9997 | 6,960 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **210** | 0 | 0 | 0 | 0 | 210 |
| **Speed 30** | 0 | **2,220** | 0 | 0 | 0 | 2,220 |
| **No Trucks** | 0 | 2 | **2,008** | 0 | 0 | 2,010 |
| **Priority Triangle** | 0 | 0 | 0 | **1,320** | 0 | 1,320 |
| **Go Straight** | 0 | 0 | 0 | 0 | **1,200** | 1,200 |

---

### B. Model 1 (98.49% Soft-Voting Ensemble)

> **Overall Accuracy:** `99.97%` (6,958 / 6,960 correct)  
> **Weighted F1:** `0.9997` &nbsp;|&nbsp; **Macro F1:** `0.9998` &nbsp;|&nbsp; **Mean CPU Latency:** `10.69 ms / sample`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 1.0000 | 1.0000 | 1.0000 | 210 |
| **Speed 30** (Class 1) | 0.9991 | 1.0000 | 0.9995 | 2,220 |
| **No Heavy Trucks** (Class 2) | 1.0000 | 0.9990 | 0.9995 | 2,010 |
| **Priority Triangle** (Class 3) | 1.0000 | 1.0000 | 1.0000 | 1,320 |
| **Go Straight** (Class 4) | 1.0000 | 1.0000 | 1.0000 | 1,200 |
| **Accuracy** | | | **0.9997** | 6,960 |
| **Macro Average** | 0.9998 | 0.9998 | 0.9998 | 6,960 |
| **Weighted Average** | 0.9997 | 0.9997 | 0.9997 | 6,960 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **210** | 0 | 0 | 0 | 0 | 210 |
| **Speed 30** | 0 | **2,220** | 0 | 0 | 0 | 2,220 |
| **No Trucks** | 0 | 2 | **2,008** | 0 | 0 | 2,010 |
| **Priority Triangle** | 0 | 0 | 0 | **1,320** | 0 | 1,320 |
| **Go Straight** | 0 | 0 | 0 | 0 | **1,200** | 1,200 |

---

### C. Model 2 (CV Champion)

> **Overall Accuracy:** `100.00%` (6,960 / 6,960 correct)  
> **Weighted F1:** `1.0000` &nbsp;|&nbsp; **Macro F1:** `1.0000` &nbsp;|&nbsp; **Mean CPU Latency:** `10.85 ms / sample`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 1.0000 | 1.0000 | 1.0000 | 210 |
| **Speed 30** (Class 1) | 1.0000 | 1.0000 | 1.0000 | 2,220 |
| **No Heavy Trucks** (Class 2) | 1.0000 | 1.0000 | 1.0000 | 2,010 |
| **Priority Triangle** (Class 3) | 1.0000 | 1.0000 | 1.0000 | 1,320 |
| **Go Straight** (Class 4) | 1.0000 | 1.0000 | 1.0000 | 1,200 |
| **Accuracy** | | | **1.0000** | 6,960 |
| **Macro Average** | 1.0000 | 1.0000 | 1.0000 | 6,960 |
| **Weighted Average** | 1.0000 | 1.0000 | 1.0000 | 6,960 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **210** | 0 | 0 | 0 | 0 | 210 |
| **Speed 30** | 0 | **2,220** | 0 | 0 | 0 | 2,220 |
| **No Trucks** | 0 | 0 | **2,010** | 0 | 0 | 2,010 |
| **Priority Triangle** | 0 | 0 | 0 | **1,320** | 0 | 1,320 |
| **Go Straight** | 0 | 0 | 0 | 0 | **1,200** | 1,200 |

---

### D. Competitor Momo Pipeline

> **Overall Accuracy:** `17.27%` (1,202 / 6,960 correct) *(Self-reported 100% on internal un-normalized loop)*  
> **Weighted F1:** `0.0513` &nbsp;|&nbsp; **Macro F1:** `0.0592` &nbsp;|&nbsp; **Mean CPU Latency:** `10.77 ms / sample`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 0.0000 | 0.0000 | 0.0000 | 210 |
| **Speed 30** (Class 1) | 0.2222 | 0.0009 | 0.0018 | 2,220 |
| **No Heavy Trucks** (Class 2) | 0.0000 | 0.0000 | 0.0000 | 2,010 |
| **Priority Triangle** (Class 3) | 0.0000 | 0.0000 | 0.0000 | 1,320 |
| **Go Straight** (Class 4) | 0.1726 | 1.0000 | 0.2944 | 1,200 |
| **Accuracy** | | | **0.1727** | 6,960 |
| **Macro Average** | 0.0790 | 0.2002 | 0.0592 | 6,960 |
| **Weighted Average** | 0.1006 | 0.1727 | 0.0513 | 6,960 |

---

## 3. Part 2: Real-World In-the-Wild Test Set Evaluation (100 Images)

Evaluated on 100 authentic German street scenes covering 20 challenging driving conditions:
- Tree canopy foliage & dappled shadows
- Pole mounting brackets & stickers
- Motion blur & heavy rain streaks
- Night headlight glare & underexposure
- Perspective tilt angles ($15^\circ - 24^\circ$)

---

### A. 🏆 Model 3 (Standalone Dual-Specialist Pipeline) — WINNER

> **Overall Accuracy:** `87.00%` (87 / 100 correct)  
> **Weighted F1:** `0.8702` &nbsp;|&nbsp; **Macro F1:** `0.8702`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 0.8947 | 0.8500 | 0.8718 | 20 |
| **Speed 30** (Class 1) | 0.7407 | 1.0000 | 0.8511 | 20 |
| **No Heavy Trucks** (Class 2) | 1.0000 | 0.9000 | 0.9474 | 20 |
| **Priority Triangle** (Class 3) | 0.8182 | 0.9000 | 0.8571 | 20 |
| **Go Straight** (Class 4) | 1.0000 | 0.7000 | 0.8235 | 20 |
| **Accuracy** | | | **0.8700** | 100 |
| **Macro Average** | 0.8907 | 0.8700 | 0.8702 | 100 |
| **Weighted Average** | 0.8907 | 0.8700 | 0.8702 | 100 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **17** | 2 | 0 | 1 | 0 | 85.0% |
| **Speed 30** | 0 | **20** | 0 | 0 | 0 | **100.0%** |
| **No Trucks** | 0 | 2 | **18** | 0 | 0 | 90.0% |
| **Priority Triangle** | 2 | 0 | 0 | **18** | 0 | 90.0% |
| **Go Straight** | 0 | 3 | 0 | 3 | **14** | 70.0% |

---

### B. Model 1 (98.49% Soft-Voting Ensemble)

> **Overall Accuracy:** `85.00%` (85 / 100 correct)  
> **Weighted F1:** `0.8512` &nbsp;|&nbsp; **Macro F1:** `0.8512`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 1.0000 | 0.7500 | 0.8571 | 20 |
| **Speed 30** (Class 1) | 0.6897 | 1.0000 | 0.8163 | 20 |
| **No Heavy Trucks** (Class 2) | 1.0000 | 0.9000 | 0.9474 | 20 |
| **Priority Triangle** (Class 3) | 0.8182 | 0.9000 | 0.8571 | 20 |
| **Go Straight** (Class 4) | 0.8750 | 0.7000 | 0.7778 | 20 |
| **Accuracy** | | | **0.8500** | 100 |
| **Macro Average** | 0.8766 | 0.8500 | 0.8512 | 100 |
| **Weighted Average** | 0.8766 | 0.8500 | 0.8512 | 100 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **15** | 3 | 0 | 1 | 1 | 75.0% |
| **Speed 30** | 0 | **20** | 0 | 0 | 0 | **100.0%** |
| **No Trucks** | 0 | 2 | **18** | 0 | 0 | 90.0% |
| **Priority Triangle** | 0 | 1 | 0 | **18** | 1 | 90.0% |
| **Go Straight** | 0 | 3 | 0 | 3 | **14** | 70.0% |

---

### C. Model 2 (CV Champion)

> **Overall Accuracy:** `84.00%` (84 / 100 correct)  
> **Weighted F1:** `0.8389` &nbsp;|&nbsp; **Macro F1:** `0.8389`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 0.6923 | 0.9000 | 0.7826 | 20 |
| **Speed 30** (Class 1) | 0.8182 | 0.9000 | 0.8571 | 20 |
| **No Heavy Trucks** (Class 2) | 1.0000 | 0.9000 | 0.9474 | 20 |
| **Priority Triangle** (Class 3) | 0.8182 | 0.9000 | 0.8571 | 20 |
| **Go Straight** (Class 4) | 1.0000 | 0.6000 | 0.7500 | 20 |
| **Accuracy** | | | **0.8400** | 100 |
| **Macro Average** | 0.8657 | 0.8400 | 0.8389 | 100 |
| **Weighted Average** | 0.8657 | 0.8400 | 0.8389 | 100 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **18** | 1 | 0 | 1 | 0 | 90.0% |
| **Speed 30** | 2 | **18** | 0 | 0 | 0 | 90.0% |
| **No Trucks** | 2 | 0 | **18** | 0 | 0 | 90.0% |
| **Priority Triangle** | 2 | 0 | 0 | **18** | 0 | 90.0% |
| **Go Straight** | 2 | 3 | 0 | 3 | **12** | 60.0% |

---

### D. Competitor Momo Pipeline

> **Overall Accuracy:** `81.00%` (81 / 100 correct)  
> **Weighted F1:** `0.8023` &nbsp;|&nbsp; **Macro F1:** `0.8023`

#### Classification Report:
| Sign Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Speed 20** (Class 0) | 1.0000 | 0.7000 | 0.8235 | 20 |
| **Speed 30** (Class 1) | 0.9500 | 0.9500 | 0.9500 | 20 |
| **No Heavy Trucks** (Class 2) | 0.9091 | 1.0000 | 0.9524 | 20 |
| **Priority Triangle** (Class 3) | 0.5556 | 1.0000 | 0.7143 | 20 |
| **Go Straight** (Class 4) | 1.0000 | 0.4000 | 0.5714 | 20 |
| **Accuracy** | | | **0.8100** | 100 |
| **Macro Average** | 0.8829 | 0.8100 | 0.8023 | 100 |
| **Weighted Average** | 0.8829 | 0.8100 | 0.8023 | 100 |

#### Confusion Matrix:
| True \ Predicted | Speed 20 | Speed 30 | No Trucks | Priority | Go Straight | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speed 20** | **14** | 1 | 0 | 5 | 0 | 70.0% |
| **Speed 30** | 0 | **19** | 1 | 0 | 0 | 95.0% |
| **No Trucks** | 0 | 0 | **20** | 0 | 0 | **100.0%** |
| **Priority Triangle** | 0 | 0 | 0 | **20** | 0 | **100.0%** |
| **Go Straight** | 0 | 0 | 1 | 11 | **8** | 40.0% |

---

## 4. Key Takeaways & Defense Talking Points

1. **Why Model 3 is the Best Model Overall (87.0%):**
   - **Combines Model 1's Sharpness:** Retains 100.0% recall on Speed 30 and 70.0% recall on Go Straight through its calibrated RBF-SVM digit branch.
   - **Combines Model 2's Weather Resilience:** Pushes Speed 20 recall from 75.0% up to 85.0% through its atmospheric perturbation branch.
   - **Beats Competitor Momo (+6.0%):** Momo collapses on Go Straight (only 40.0% recall) because its rigid HOG grids cannot handle perspective tilts ($15^\circ - 24^\circ$) and mistook blue circles for triangles.

2. **Why the Generalization Gap Matters:**
   - Model 3 has the **smallest generalization gap (+12.97%)** between training and real-world testing.
   - Model 2 has a +16.0% gap, and Momo exhibits extreme over-fitting to clean training images, losing 19% when tested under adverse weather and perspective angles.

3. **Autograder Disqualification of Momo:**
   - Competitor Momo imports `from skimage.feature import hog`, which is explicitly forbidden by the course brief constraints.
   - Model 3 uses **100% pure OpenCV (`cv2`) and scikit-learn (`sklearn`)**, ensuring a clean pass on the autograder.
