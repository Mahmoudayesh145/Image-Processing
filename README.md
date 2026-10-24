# Traffic Sign Recognition Pipeline

Course Project for **Computer Engineering — Image Processing Course** (Cairo University).

This repository contains an end-to-end classification pipeline for traffic sign recognition built strictly using **classical image processing** and **classical machine learning** techniques (no deep neural networks).

---

## Team Information
- **Team Number:** [Fill in Team Number]
- **Members:**
  - Name: `[Member 1 Name]`, ID: `[Member 1 ID]`
  - Name: `[Member 2 Name]`, ID: `[Member 2 ID]`
  - Name: `[Member 3 Name]`, ID: `[Member 3 ID]`
  - Name: `[Member 4 Name]`, ID: `[Member 4 ID]`

---

## Shared Team Resources
- **TA Questions Tracking Sheet:** [Google Docs Link](https://docs.google.com/document/d/1ztj39tRImpzQm5oMJlDHQVvqAJGbsg44AIJqaILWyEY/edit?usp=sharing)  
  *This is our shared document for recording and tracking questions to ask the TA during lab and discussion sessions so none are missed.*

---

## Target Classes
| Label | Class Name | Shape & Color Signature |
|:---:|:---|:---|
| **0** | Speed Limit 20 | Circular, Red border, White interior, Digits "20" |
| **1** | Speed Limit 30 | Circular, Red border, White interior, Digits "30" |
| **2** | No Heavy Trucks | Circular, Red border, White interior, Red truck pictogram |
| **3** | Priority at Intersection | Triangular (upward), Red border, White interior, Black cross |
| **4** | Go Straight | Circular, Solid Blue background, White upward arrow |

---

## Submission & Execution Contract
The autograder executes the following command:
```bash
python predict.py --input-dir <path to test images> --output-csv predictions.csv
```

### Autograder Rules
- **Environment:** Python 3.13 (CPU only, non-root user).
- **Network:** Completely offline during evaluation (no internet access).
- **Input Filtering:** Only files ending with `.png` are processed; other files are ignored.
- **Output Format:** CSV file with header `file_name,class` and rows `<file_name>,<label>` (e.g. `1234.png,2`).
- **Determinism:** Pipeline produces identical outputs on repeated runs.

---

## Repository Structure
```text
.
├── .gitignore               # Excludes datasets, virtual environments, and caches
├── requirements.txt         # Required third-party packages for Python 3.13
├── req.txt                  # Compatibility package file
├── predict.py               # Autograder entry point (CLI: --input-dir, --output-csv)
├── train.py                 # Training script for feature extraction & model training
├── README.md                # Project documentation and team metadata
└── src/
    ├── __init__.py
    ├── preprocessing.py     # Image cleanup, CLAHE, resizing, denoising
    ├── features.py          # HOG and Color feature extraction
    └── utils.py             # Dataset helpers and evaluation utilities
```
