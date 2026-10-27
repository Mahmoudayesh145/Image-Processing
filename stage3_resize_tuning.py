"""
Stage 3 Tuning: Image Resolution S x S & Aspect Ratio Handling
=============================================================
Evaluates candidates across the frozen 5 folds:
- S in {32, 40, 48, 64}
- Interpolation when upscaling: INTER_LINEAR vs INTER_CUBIC
- Aspect ratio handling: direct stretch vs edge-replicate padding to square

All candidates use the proxy model:
  Grayscale -> Percentile stretch [2, 98] -> HOG (9 ori, 8x8 cell, 2x2 block, L2-Hys) -> SVC(C=10, gamma='scale')
Decided by:
  Rank by mean weighted F1 across the 5 folds.
  Paired check: improvement over B0 (48x48) must exceed noise floor (0.73%), in >= 4/5 folds.
  Ties go to the smaller S (lower compute/memory).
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

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")


def resize_image(img_bgr: np.ndarray, target_size: int, upscale_interp=cv2.INTER_LINEAR, pad_square=False) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    
    if pad_square and (w != h):
        max_dim = max(h, w)
        pad_top = (max_dim - h) // 2
        pad_bottom = max_dim - h - pad_top
        pad_left = (max_dim - w) // 2
        pad_right = max_dim - w - pad_left
        img_bgr = cv2.copyMakeBorder(
            img_bgr, pad_top, pad_bottom, pad_left, pad_right,
            borderType=cv2.BORDER_REPLICATE
        )
        h, w = img_bgr.shape[:2]

    interp = cv2.INTER_AREA if (h >= target_size and w >= target_size) else upscale_interp
    return cv2.resize(img_bgr, (target_size, target_size), interpolation=interp)


def extract_features(img_bgr: np.ndarray, target_size: int, upscale_interp=cv2.INTER_LINEAR, pad_square=False) -> np.ndarray:
    resized = resize_image(img_bgr, target_size, upscale_interp, pad_square)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    p2, p98 = np.percentile(gray, [2, 98])
    if p98 > p2:
        stretched = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    else:
        stretched = gray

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


def evaluate_config(config_name: str, target_size: int, upscale_interp, pad_square: bool, df: pd.DataFrame, noise_floor: float):
    print(f"\n--- Testing Configuration: {config_name} (S={target_size}, pad={pad_square}) ---")
    cache_file = OUTPUT_DIR / f"features_{config_name}.joblib"
    
    if cache_file.is_file():
        print(f"Loading cached features from {cache_file}...")
        features = joblib.load(cache_file)
    else:
        features = []
        for path in tqdm(df["file_path"], desc=f"Extracting {config_name}", leave=False):
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            feat = extract_features(img, target_size, upscale_interp, pad_square)
            features.append(feat)
        features = np.array(features, dtype=np.float32)
        joblib.dump(features, cache_file)
        print(f"Cached {features.shape} features ({features.nbytes / 1e6:.1f} MB)")

    # Evaluate across 5 folds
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

    print(f"  Folds Weighted F1: {[round(s * 100, 2) for s in fold_scores]}")
    print(f"  Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | OOF Macro: {oof_macro * 100:.2f}%")
    print(f"  Runtime: {elapsed:.1f}s | Feature Dim: {features.shape[1]}")

    return {
        "config_name": config_name,
        "target_size": target_size,
        "pad_square": pad_square,
        "feature_dim": int(features.shape[1]),
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "fold_scores": [round(s * 100, 3) for s in fold_scores],
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73  # from Step 0

    configs = [
        ("S32_linear", 32, cv2.INTER_LINEAR, False),
        ("S40_linear", 40, cv2.INTER_LINEAR, False),
        ("S48_linear_B0", 48, cv2.INTER_LINEAR, False),
        ("S64_linear", 64, cv2.INTER_LINEAR, False),
        ("S48_cubic", 48, cv2.INTER_CUBIC, False),
        ("S48_pad_replicate", 48, cv2.INTER_LINEAR, True),
    ]

    results = []
    for name, s, interp, pad in configs:
        res = evaluate_config(name, s, interp, pad, df, noise_floor)
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("STAGE 3 RESIZE & RESOLUTION COMPARISON SUMMARY")
    print("=" * 80)
    print(results_df[["config_name", "target_size", "feature_dim", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "runtime_s"]])

    # Log each configuration to results.csv
    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_3_Resize",
            "description": f"Config: {res['config_name']}, S={res['target_size']}, dim={res['feature_dim']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 3 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
