# Head-to-Head Benchmark: Momo's Pipeline vs last_version_2
*Evaluated on the exact same 6,960 images, exact same StratifiedGroupKFold partitions, and exact same 5 seeds.*

## Summary Table

| Metric | Competitor Momo Pipeline | `last_version_2` (Our Model) | Difference / Winner |
| :--- | :---: | :---: | :---: |
| **Mean Accuracy** | **97.85% ± 0.10%** | **96.42% ± 0.17%** | **Momo** |
| **Mean Weighted F1** | **0.9783 ± 0.0010** | **0.9638 ± 0.0018** | **Momo** |
| **Mean Class 0 (Speed 20) Recall** | **82.1% ± 1.5%** | **70.8% ± 6.1%** | **Momo** |
| **Brief Compliance (No skimage)** | ❌ **FAILED (Used `skimage.feature.hog`)** | ✅ **100% PASSED (Clean OpenCV/Sklearn)** | **last_version_2** |
| **Pipeline Simplicity** | 2-Stage Cascade + PCA + 5 Scalers | Single Unified Scikit-Learn Pipeline | **last_version_2** |

## Per-Seed Breakdown

| Seed | Momo Accuracy | `last_version_2` Accuracy | Momo Weighted F1 | `last_version_2` Weighted F1 | Momo Class 0 Recall | `last_version_2` Class 0 Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | 97.95% | 96.49% | 0.9792 | 0.9640 | 80.5% | 62.9% |
| **100** | 97.87% | 96.71% | 0.9786 | 0.9669 | 84.3% | 77.1% |
| **2024** | 97.86% | 96.29% | 0.9784 | 0.9625 | 82.4% | 68.1% |
| **777** | 97.92% | 96.38% | 0.9790 | 0.9638 | 82.9% | 78.6% |
| **999** | 97.66% | 96.22% | 0.9764 | 0.9618 | 80.5% | 67.1% |
