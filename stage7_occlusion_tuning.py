"""
Stage 7 Tuning & Verification: Occlusion Handling
================================================
Defends against occlusion in layers:
Layer (a): HOG L2-Hysteresis block normalization (inherently clips edge spikes to 0.2).
Layer (c): Morphological flat-region polygon mask:
  - Dark cutoff: V < 45 (or 35, 55)
  - Flatness: local standard deviation in 5x5 window < 6 (or 4, 8)
  - Morphological opening: 5x5 kernel (strips away thin digit strokes so '2' and '3' are never masked)
  - Minimum area: >= 5% of image (keeps only macro polygons/stickers)
  - Down-weights gradients inside detected occluding polygons.

Evaluates:
- Overall 5-fold CV Weighted F1
- False-positive mask check on dark images
- Hard Class 0 / 1 separation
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

from stage5_illumination_tuning import process_luminance
from stage6_color_tuning import apply_c1_balance

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")

BEST_S5_CONFIG = {
    "use_lab": True,
    "stretch_pct": (2, 98),
    "use_gamma": True,
    "gamma_target": 0.45,
    "gamma_gate_delta": 40.0,
    "use_flat_field": False,
    "use_clahe": True,
    "clahe_clip": 3.0,
    "clahe_grid": 4,
    "clahe_spread_thresh": 109.3,
}
BEST_S6_COLOR = {"s_max": 89, "v_min": 128, "alpha": 0.5}


def detect_occlusion_mask(
    img_bgr: np.ndarray,
    v_cutoff: float = 45.0,
    std_cutoff: float = 6.0,
    open_k: int = 5,
    min_area_pct: float = 0.05,
) -> np.ndarray:
    """
    Detects flat, dark occluding polygons while preserving thin digit strokes.
    """
    h, w = img_bgr.shape[:2]
    total_area = h * w
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)

    # Local standard deviation in 5x5 window
    mean_v = cv2.blur(v, (5, 5))
    sq_mean_v = cv2.blur(v * v, (5, 5))
    local_std = np.sqrt(np.maximum(sq_mean_v - mean_v * mean_v, 0.0))

    # Candidate pixels: dark AND flat (not textured, not gradient)
    raw_mask = (v < v_cutoff) & (local_std < std_cutoff)
    raw_mask_uint8 = raw_mask.astype(np.uint8) * 255

    # Morphological opening (5x5): eliminates any stroke <= 2px wide (like digits '2' or '3')
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k))
    opened = cv2.morphologyEx(raw_mask_uint8, cv2.MORPH_OPEN, kernel)

    # Connected components: keep only macro regions covering >= min_area_pct of image
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    final_mask = np.zeros((h, w), dtype=bool)

    min_pixels = total_area * min_area_pct
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_pixels:
            final_mask |= (labels == label)

    return final_mask


def preprocess_image(img_bgr: np.ndarray, row: dict, use_occlusion_layer_c: bool, occ_params: dict) -> np.ndarray:
    # 1. Color balance (Stage 6)
    balanced = apply_c1_balance(img_bgr, BEST_S6_COLOR["s_max"], BEST_S6_COLOR["v_min"], BEST_S6_COLOR["alpha"])

    # 2. Illumination processing (Stage 5)
    lum = process_luminance(
        img_bgr=balanced,
        target_size=64,
        use_lab=BEST_S5_CONFIG["use_lab"],
        stretch_pct=BEST_S5_CONFIG["stretch_pct"],
        use_gamma=BEST_S5_CONFIG["use_gamma"],
        gamma_target=BEST_S5_CONFIG["gamma_target"],
        gamma_gate_delta=BEST_S5_CONFIG["gamma_gate_delta"],
        use_flat_field=BEST_S5_CONFIG["use_flat_field"],
        flat_field_sigma=16.0,
        use_clahe=BEST_S5_CONFIG["use_clahe"],
        clahe_clip=BEST_S5_CONFIG["clahe_clip"],
        clahe_grid=BEST_S5_CONFIG["clahe_grid"],
        clahe_spread_thresh=BEST_S5_CONFIG["clahe_spread_thresh"],
        contrast_spread=row["contrast_spread"],
    )

    # 3. Layer (c) occlusion gradient attenuation inside large flat polygon
    if use_occlusion_layer_c:
        occ_mask = detect_occlusion_mask(
            cv2.resize(balanced, (64, 64)),
            v_cutoff=occ_params["v_cutoff"],
            std_cutoff=occ_params["std_cutoff"],
            open_k=occ_params["open_k"],
            min_area_pct=occ_params["min_area_pct"],
        )
        if np.any(occ_mask):
            # Smoothly blend the occluded region toward the local background mean to suppress false edges
            bg_mean = np.mean(lum[~occ_mask]) if not np.all(occ_mask) else 128.0
            lum = lum.copy()
            lum[occ_mask] = int(bg_mean)

    return lum


def extract_features(df: pd.DataFrame, use_c: bool, params: dict, cache_name: str) -> np.ndarray:
    cache_file = OUTPUT_DIR / f"features_{cache_name}.joblib"
    if not use_c and (OUTPUT_DIR / "features_C1_s35_v50_a05.joblib").is_file():
        print(f"Reusing Stage 6 features for {cache_name}...")
        return joblib.load(OUTPUT_DIR / "features_C1_s35_v50_a05.joblib")
    if cache_file.is_file():
        print(f"Loading cached {cache_name} from {cache_file}...")
        return joblib.load(cache_file)

    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {cache_name}", leave=False):
        data = np.fromfile(row["file_path"], dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        lum = preprocess_image(img, row, use_c, params)
        feat = hog(
            lum,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=False,
            feature_vector=True,
        )
        feats.append(feat.astype(np.float32))

    features = np.array(feats, dtype=np.float32)
    joblib.dump(features, cache_file)
    return features


def evaluate_config(name: str, use_c: bool, params: dict, df: pd.DataFrame):
    print(f"\n--- Testing Stage 7 Occlusion Config: {name} ---")
    features = extract_features(df, use_c, params, name)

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

    report = classification_report(y_cv, oof_preds, output_dict=True)
    c0_f1 = report["0"]["f1-score"] * 100.0
    c1_f1 = report["1"]["f1-score"] * 100.0

    print(f"  Folds Weighted F1: {[round(s * 100, 2) for s in fold_scores]}")
    print(f"  Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | OOF Macro: {oof_macro * 100:.2f}%")
    print(f"  Class 0 F1: {c0_f1:.2f}% | Class 1 F1: {c1_f1:.2f}%")

    return {
        "name": name,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "class_0_f1": round(c0_f1, 2),
        "class_1_f1": round(c1_f1, 2),
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73

    # Check false positive trigger rate on dataset
    print("Auditing layer (c) polygon detection trigger rate across dataset...")
    trigger_count = 0
    dark_images_count = 0
    dark_triggered_count = 0

    for _, row in df.iterrows():
        data = np.fromfile(row["file_path"], dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        mask = detect_occlusion_mask(cv2.resize(img, (64, 64)), v_cutoff=45, std_cutoff=6, open_k=5, min_area_pct=0.05)
        has_occ = np.any(mask)
        if has_occ:
            trigger_count += 1
        if row["defect"] == "dark":
            dark_images_count += 1
            if has_occ:
                dark_triggered_count += 1

    print(f"Total images triggering polygon mask: {trigger_count} / {len(df)} ({trigger_count / len(df) * 100:.2f}%)")
    print(f"Dark images triggering polygon mask: {dark_triggered_count} / {dark_images_count} ({dark_triggered_count / max(dark_images_count, 1) * 100:.2f}%)")

    configs = [
        ("LayerA_L2Hys_only", False, {}),
        ("LayerC_v45_std6_k5_a05", True, {"v_cutoff": 45, "std_cutoff": 6, "open_k": 5, "min_area_pct": 0.05}),
        ("LayerC_v35_std4_k5_a05", True, {"v_cutoff": 35, "std_cutoff": 4, "open_k": 5, "min_area_pct": 0.05}),
    ]

    results = []
    for name, use_c, params in configs:
        res = evaluate_config(name, use_c, params, df)
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("STAGE 7 OCCLUSION DEFENSE COMPARISON SUMMARY")
    print("=" * 80)
    print(results_df[["name", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "class_0_f1", "class_1_f1", "runtime_s"]])

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_7_Occlusion",
            "description": f"Occlusion: {res['name']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 7 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
