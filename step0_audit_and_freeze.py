"""
Step 0: Audit the Dataset & Freeze the Evaluation Harness
=========================================================
According to 'Traffic Sign Recognition — Pipeline & Tuning Plan.md':
1. Data audit: image counts, tracks, native sizes, quality metrics, defect subsets.
2. Grouping key: {class_id}_{track_id} (each physical sign sequence has 30 frames).
3. Frozen 15% test split: stratified by class at the track level (seed 42).
4. Frozen 5-fold cross-validation: StratifiedGroupKFold on remaining 85% of tracks (seed 42).
5. Baseline B0: Resize to 48x48, grayscale, percentile stretch [2, 98], HOG (9 ori, 8x8 cell, 2x2 block, L2-Hys), RBF-SVM.
6. Measure noise floor across 3 fold seeds.
7. Log to results.csv.
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from tqdm import tqdm

DATA_DIR = Path("Training Set")
OUTPUT_DIR = Path("evaluation_harness")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
SPLITS_FILE = OUTPUT_DIR / "dataset_splits.csv"
AUDIT_FILE = OUTPUT_DIR / "data_audit.csv"
AUDIT_SUMMARY_FILE = OUTPUT_DIR / "audit_summary.json"
RESULTS_FILE = Path("results.csv")


def measure_stage2_quality(img_bgr: np.ndarray) -> dict:
    """
    Stage 2 quality metrics on raw pixels before resizing or enhancement:
    - mean_v: mean Value channel in HSV (0..255)
    - mean_s: mean Saturation channel in HSV (0..255)
    - contrast_spread: 95th - 5th percentile of grayscale intensity
    - laplacian_var: log of variance of Laplacian (sharpness)
    - smaller_side: log of min(H, W)
    """
    h, w = img_bgr.shape[:2]
    smaller_side = min(h, w)
    log_size = float(np.log(max(smaller_side, 1)))

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p5, p95 = np.percentile(gray, [5, 95])
    contrast_spread = float(p95 - p5)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    log_lap_var = float(np.log(max(lap_var, 1e-4)))

    return {
        "height": h,
        "width": w,
        "aspect_ratio": float(w / max(h, 1)),
        "mean_s": mean_s,
        "mean_v": mean_v,
        "contrast_spread": contrast_spread,
        "laplacian_var": lap_var,
        "log_laplacian_var": log_lap_var,
        "log_size": log_size,
    }


def classify_defect(row: dict) -> str:
    """
    Rule-based defect tagging based on raw pixel quality metrics.
    """
    if row["mean_v"] < 65:
        return "dark"
    elif row["mean_v"] > 185:
        return "overexposed"
    elif row["laplacian_var"] < 50:
        return "blurred"
    elif row["mean_s"] < 40 and row["contrast_spread"] < 110:
        return "washed_out"
    return "normal"


def audit_dataset():
    print("[1/5] Auditing dataset from", DATA_DIR, "...")
    records = []
    
    # Process only class directories 0, 1, 2, 3, 4
    for c in range(5):
        c_dir = DATA_DIR / str(c)
        if not c_dir.is_dir():
            print(f"Warning: directory {c_dir} not found")
            continue
        png_files = sorted(c_dir.glob("*.png"))
        print(f"  Class {c}: {len(png_files)} images")
        for f in tqdm(png_files, desc=f"Audit Class {c}", leave=False):
            # parse track id: {class}_{track_id}_{frame_id}.png
            stem_parts = f.stem.split("_")
            track_num = stem_parts[1] if len(stem_parts) > 1 else "0"
            track_id = f"c{c}_t{track_num}"
            
            # read image
            data = np.fromfile(str(f), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                print(f"Error reading {f}")
                continue
                
            q = measure_stage2_quality(img)
            record = {
                "file_path": str(f),
                "file_name": f.name,
                "class": c,
                "track_id": track_id,
                **q
            }
            record["defect"] = classify_defect(record)
            records.append(record)

    df = pd.DataFrame(records)
    df.to_csv(AUDIT_FILE, index=False)
    print(f"Total images audited: {len(df)}")
    print(f"Total unique tracks: {df['track_id'].nunique()}")

    summary = {
        "total_images": int(len(df)),
        "class_counts": df["class"].value_counts().to_dict(),
        "track_counts": df.groupby("class")["track_id"].nunique().to_dict(),
        "width_stats": {k: float(v) for k, v in df["width"].describe().to_dict().items()},
        "height_stats": {k: float(v) for k, v in df["height"].describe().to_dict().items()},
        "defect_counts": df["defect"].value_counts().to_dict(),
    }
    with open(AUDIT_SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved audit to {AUDIT_FILE} and {AUDIT_SUMMARY_FILE}")
    return df


def create_frozen_splits(df: pd.DataFrame):
    """
    Freeze evaluation:
    - 15% locked test set by track, stratified by class (seed 42).
    - 5 folds StratifiedGroupKFold on remaining 85% (seed 42).
    """
    print("\n[2/5] Creating frozen splits (15% locked test, 5-fold CV on train)...")
    
    # Create track-level table
    tracks = df.groupby("track_id").agg({
        "class": "first",
        "file_name": "count"
    }).reset_index()

    # Stratified split for test tracks
    # We want ~15% test set. Using StratifiedGroupKFold with 7 splits -> 1/7 ~ 14.3% or 6 splits -> 1/6 ~ 16.7%
    sgkf_test = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf_test.split(tracks, tracks["class"], groups=tracks["track_id"]))
    
    test_tracks = set(tracks.iloc[test_idx]["track_id"])
    train_tracks = set(tracks.iloc[train_idx]["track_id"])
    
    # Now split train_tracks into 5 StratifiedGroupKFold folds
    train_df_tracks = tracks[tracks["track_id"].isin(train_tracks)].reset_index(drop=True)
    sgkf_5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    track_to_split = {}
    for t in test_tracks:
        track_to_split[t] = "test"
        
    for fold_id, (_, val_idx) in enumerate(sgkf_5.split(train_df_tracks, train_df_tracks["class"], groups=train_df_tracks["track_id"])):
        for t in train_df_tracks.iloc[val_idx]["track_id"]:
            track_to_split[t] = f"fold_{fold_id}"

    df["split"] = df["track_id"].map(track_to_split)
    df.to_csv(SPLITS_FILE, index=False)
    
    split_summary = df.groupby(["split", "class"]).size().unstack(fill_value=0)
    print("Split distribution across classes:\n", split_summary)
    print(f"Saved split metadata to {SPLITS_FILE}")
    return df


def b0_preprocess(img_bgr: np.ndarray, target_size=48) -> np.ndarray:
    """
    Baseline B0 Preprocessing:
    - Resize to 48x48 (INTER_AREA if shrinking, INTER_LINEAR if enlarging)
    - Convert to grayscale
    - Percentile stretch [2, 98] to [0, 255]
    """
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if (h >= target_size and w >= target_size) else cv2.INTER_LINEAR
    resized = cv2.resize(img_bgr, (target_size, target_size), interpolation=interp)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    p2, p98 = np.percentile(gray, [2, 98])
    if p98 > p2:
        stretched = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    else:
        stretched = gray
    return stretched


def b0_extract_features(img_gray_stretched: np.ndarray) -> np.ndarray:
    """
    Baseline B0 Features:
    - skimage.feature.hog:
      9 orientations, 8x8 pixels per cell, 2x2 cells per block, block_norm='L2-Hys', transform_sqrt=False.
      On 48x48: (48/8 - 1) = 5 blocks in each dim -> 5 * 5 * (2*2*9) = 900 features.
    """
    feat = hog(
        img_gray_stretched,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    )
    return feat.astype(np.float32)


def run_baseline_b0(df: pd.DataFrame):
    print("\n[3/5] Extracting B0 features for all images...")
    cache_path = OUTPUT_DIR / "b0_features.joblib"
    if cache_path.is_file():
        print(f"Loading cached B0 features from {cache_path}...")
        features = joblib.load(cache_path)
    else:
        features = []
        for path in tqdm(df["file_path"], desc="B0 Feature Extraction"):
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            proc = b0_preprocess(img, target_size=48)
            feat = b0_extract_features(proc)
            features.append(feat)
        features = np.array(features, dtype=np.float32)
        joblib.dump(features, cache_path)
        print(f"Cached {features.shape} features to {cache_path}")

    # Cross-validation on 5 frozen folds (excluding test split)
    print("\n[4/5] Evaluating Baseline B0 on 5-fold CV...")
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
        
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
        clf.fit(X_cv[train_mask], y_cv[train_mask])
        
        preds = clf.predict(X_cv[val_mask])
        oof_preds[val_mask] = preds
        
        f1_wt = f1_score(y_cv[val_mask], preds, average="weighted")
        f1_mc = f1_score(y_cv[val_mask], preds, average="macro")
        fold_scores.append({"fold": fold, "weighted_f1": f1_wt, "macro_f1": f1_mc})
        print(f"  Fold {fold}: Weighted F1 = {f1_wt * 100:.2f}%, Macro F1 = {f1_mc * 100:.2f}%")

    cv_duration = time.time() - t0
    w_f1s = [f["weighted_f1"] for f in fold_scores]
    mean_w_f1 = np.mean(w_f1s)
    std_w_f1 = np.std(w_f1s)
    overall_w_f1 = f1_score(y_cv, oof_preds, average="weighted")
    overall_mc_f1 = f1_score(y_cv, oof_preds, average="macro")
    
    print("\nBaseline B0 CV Results:")
    print(f"  Mean Weighted F1 across folds: {mean_w_f1 * 100:.2f}% ± {std_w_f1 * 100:.2f}%")
    print(f"  Overall OOF Weighted F1: {overall_w_f1 * 100:.2f}%")
    print(f"  Overall OOF Macro F1:    {overall_mc_f1 * 100:.2f}%")

    # Per-class metrics
    print("\nClassification Report (OOF predictions):")
    print(classification_report(y_cv, oof_preds, digits=4))
    
    # Per-defect metrics
    cv_df["pred"] = oof_preds
    cv_df["correct"] = (cv_df["class"] == cv_df["pred"])
    print("\nPer-Defect Performance:")
    defect_perf = cv_df.groupby("defect").agg(
        total=("correct", "count"),
        accuracy=("correct", "mean"),
    )
    for defect, grp in cv_df.groupby("defect"):
        wf1 = f1_score(grp["class"], grp["pred"], average="weighted", zero_division=0)
        defect_perf.loc[defect, "weighted_f1"] = wf1
    print(defect_perf)

    # 5. Measure Noise Floor across 3 fold seeds
    print("\n[5/5] Measuring Noise Floor across 3 different split seeds (42, 100, 2024)...")
    tracks = cv_df.groupby("track_id").agg({"class": "first"}).reset_index()
    seed_scores = []
    
    for seed in [42, 100, 2024]:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        seed_f1s = []
        for train_idx, val_idx in sgkf.split(tracks, tracks["class"], groups=tracks["track_id"]):
            val_tracks = set(tracks.iloc[val_idx]["track_id"])
            val_mask = cv_df["track_id"].isin(val_tracks).values
            train_mask = ~val_mask
            
            clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
            clf.fit(X_cv[train_mask], y_cv[train_mask])
            preds = clf.predict(X_cv[val_mask])
            seed_f1s.append(f1_score(y_cv[val_mask], preds, average="weighted"))
        seed_mean = np.mean(seed_f1s)
        seed_scores.append(seed_mean)
        print(f"  Seed {seed} Mean Weighted F1: {seed_mean * 100:.2f}%")
        
    noise_floor = np.max(seed_scores) - np.min(seed_scores)
    print(f"\n=> Estimated Noise Floor (max spread across seeds): {noise_floor * 100:.2f} percentage points")

    # Log baseline to results.csv
    log_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": "B0_baseline",
        "description": "48x48, gray, stretch[2,98], HOG(9,8,2), RBF-SVC(C=10,scale)",
        "mean_weighted_f1": round(mean_w_f1 * 100, 3),
        "std_weighted_f1": round(std_w_f1 * 100, 3),
        "overall_oof_weighted_f1": round(overall_w_f1 * 100, 3),
        "overall_oof_macro_f1": round(overall_mc_f1 * 100, 3),
        "noise_floor": round(noise_floor * 100, 3),
        "runtime_s": round(cv_duration, 1),
    }
    
    log_df = pd.DataFrame([log_entry])
    if RESULTS_FILE.is_file():
        log_df.to_csv(RESULTS_FILE, mode="a", header=False, index=False)
    else:
        log_df.to_csv(RESULTS_FILE, index=False)
    print(f"Logged B0 results to {RESULTS_FILE}")

    # Fit final B0 model on ALL train_cv data and test predict.py compatibility
    print("\nFitting full B0 model on train_cv set for predict.py verification...")
    full_clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
    full_clf.fit(X_cv, y_cv)
    joblib.dump(full_clf, OUTPUT_DIR / "b0_model.joblib")
    print(f"Saved b0_model.joblib ({OUTPUT_DIR / 'b0_model.joblib'})")


if __name__ == "__main__":
    df = audit_dataset()
    df = create_frozen_splits(df)
    run_baseline_b0(df)
