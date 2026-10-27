"""
Stage 4 Tuning: Denoising & Edge-Preserving Filters
==================================================
Evaluates candidate denoising methods applied before contrast stretching:
- none (current best S=64 baseline)
- median 3x3 (ungated and gated by sharpness)
- bilateral filter (diameter 5, sigmaSpace 3, sigmaColor in {10, 20, 40}, ungated and gated)
- Gaussian smoothing (sigma in {0.5, 0.8})

Gating rule: If log_laplacian_sharpness < 6.22 (bottom 20% of training set), skip smoothing.
"""

import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import classification_report, f1_score
from sklearn.svm import SVC
from tqdm import tqdm

from pipeline.quality import QualityExtractor

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
AUDIT_FILE = Path("evaluation_harness/data_audit.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")


def apply_denoise(img_bgr: np.ndarray, method: str, log_sharpness: float, blur_thresh: float) -> np.ndarray:
    if method == "none":
        return img_bgr

    # Check gating
    if "gated" in method and (log_sharpness < blur_thresh):
        return img_bgr  # Skip denoising on already-blurred images

    if method.startswith("median_3x3"):
        return cv2.medianBlur(img_bgr, 3)
    elif method.startswith("bilateral_s10"):
        return cv2.bilateralFilter(img_bgr, d=5, sigmaColor=10, sigmaSpace=3)
    elif method.startswith("bilateral_s20"):
        return cv2.bilateralFilter(img_bgr, d=5, sigmaColor=20, sigmaSpace=3)
    elif method.startswith("bilateral_s40"):
        return cv2.bilateralFilter(img_bgr, d=5, sigmaColor=40, sigmaSpace=3)
    elif method.startswith("gaussian_s05"):
        return cv2.GaussianBlur(img_bgr, (3, 3), 0.5)
    elif method.startswith("gaussian_s08"):
        return cv2.GaussianBlur(img_bgr, (3, 3), 0.8)
    else:
        return img_bgr


def preprocess_and_extract(img_bgr: np.ndarray, method: str, log_sharpness: float, blur_thresh: float, target_size=64) -> np.ndarray:
    # 1. Denoise
    denoised = apply_denoise(img_bgr, method, log_sharpness, blur_thresh)
    
    # 2. Resize to 64x64
    h, w = denoised.shape[:2]
    interp = cv2.INTER_AREA if (h >= target_size and w >= target_size) else cv2.INTER_LINEAR
    resized = cv2.resize(denoised, (target_size, target_size), interpolation=interp)
    
    # 3. Grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    # 4. Percentile stretch [2, 98]
    p2, p98 = np.percentile(gray, [2, 98])
    if p98 > p2:
        stretched = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    else:
        stretched = gray

    # 5. HOG feature extraction
    feat = hog(
        stretched,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    )
    return feat.astype(np.float32)


def evaluate_method(name: str, df: pd.DataFrame, blur_thresh: float, noise_floor: float):
    print(f"\n--- Testing Denoise Configuration: {name} ---")
    cache_file = OUTPUT_DIR / f"features_denoise_{name}.joblib"
    
    if name == "none" and (OUTPUT_DIR / "features_S64_linear.joblib").is_file():
        print(f"Reusing Stage 3 features for 'none'...")
        features = joblib.load(OUTPUT_DIR / "features_S64_linear.joblib")
    elif cache_file.is_file():
        print(f"Loading cached features from {cache_file}...")
        features = joblib.load(cache_file)
    else:
        features = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {name}", leave=False):
            data = np.fromfile(row["file_path"], dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            feat = preprocess_and_extract(img, name, row["log_laplacian_var"], blur_thresh, target_size=64)
            features.append(feat)
        features = np.array(features, dtype=np.float32)
        joblib.dump(features, cache_file)

    # 5-fold CV
    is_train_cv = df["split"].str.startswith("fold_")
    cv_df = df[is_train_cv].reset_index(drop=True)
    X_cv = features[is_train_cv.values]
    y_cv = cv_df["class"].values

    fold_scores = []
    oof_preds = np.zeros(len(cv_df), dtype=int)
    t0 = time.time()
    
    for fold in range(5):
        val_mask = (cv_df["split"] == f"fold_{fold}").values
        train_mask = ~val_mask
        
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
        clf.fit(X_cv[train_mask], y_cv[train_mask])
        preds = clf.predict(X_cv[val_mask])
        oof_preds[val_mask] = preds
        
        f1_wt = f1_score(y_cv[val_mask], preds, average="weighted")
        fold_scores.append(f1_wt)

    elapsed = time.time() - t0
    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))
    oof_weighted = float(f1_score(y_cv, oof_preds, average="weighted"))
    oof_macro = float(f1_score(y_cv, oof_preds, average="macro"))

    # Per-defect analysis
    cv_df["pred"] = oof_preds
    cv_df["correct"] = (cv_df["class"] == cv_df["pred"])
    defect_f1s = {}
    for defect, grp in cv_df.groupby("defect"):
        wf1 = f1_score(grp["class"], grp["pred"], average="weighted", zero_division=0)
        defect_f1s[defect] = round(wf1 * 100, 2)

    print(f"  Folds Weighted F1: {[round(s * 100, 2) for s in fold_scores]}")
    print(f"  Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | OOF Macro: {oof_macro * 100:.2f}%")
    print(f"  Defect F1s: {defect_f1s}")

    return {
        "name": name,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "fold_scores": [round(s * 100, 3) for s in fold_scores],
        "defect_f1s": defect_f1s,
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    
    with open("evaluation_harness/quality_thresholds.json") as f:
        thresholds = json.load(f)
    blur_thresh = thresholds["sharpness_20th"]
    noise_floor = 0.73

    methods = [
        "none",
        "median_3x3",
        "median_3x3_gated",
        "bilateral_s10",
        "bilateral_s20",
        "bilateral_s20_gated",
        "gaussian_s05",
        "gaussian_s08",
    ]

    results = []
    for m in methods:
        res = evaluate_method(m, df, blur_thresh, noise_floor)
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("STAGE 4 DENOISING COMPARISON SUMMARY")
    print("=" * 80)
    print(results_df[["name", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "runtime_s"]])

    # Log each configuration to results.csv
    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_4_Denoise",
            "description": f"Denoise: {res['name']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 4 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
