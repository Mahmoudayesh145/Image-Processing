"""
model2/robustness_test.py
================================================================================
Task 5: Realistic Image Degradation Robustness Audit
================================================================================
Evaluates the trained model on held-out validation images under 3 synthetic
environmental corruptions without training on them:
  1. Motion / Camera Blur: Gaussian Blur (sigma=1.2, ksize=5x5)
  2. Severe Underexposure / Tunnel Darkness: Gamma Darkening (gamma=1.8, I' = I^1.8)
  3. Direct Sunlight Glare / Overexposure: Additive Washout (I' = clip(I + 50, 0, 255))

Reports:
  - Clean Baseline Accuracy & Weighted F1
  - Degraded Accuracy & Weighted F1
  - Performance delta and degradation resistance
"""

import pathlib
import sys
import time
import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model2.cache_dataset import load_cached_dataset
from model2.features import GroupScaleTransformer, extract_features_10groups
from model2.preprocessing import preprocess_image

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


def apply_blur(img: np.ndarray) -> np.ndarray:
    """Simulates motion blur or out-of-focus camera."""
    return cv2.GaussianBlur(img, (5, 5), sigmaX=1.2)


def apply_darkening(img: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    """Simulates deep shadows or overcast / tunnel driving."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)


def apply_glare(img: np.ndarray, offset: int = 50) -> np.ndarray:
    """Simulates direct headlamp glare or solar reflection."""
    return np.clip(img.astype(np.int16) + offset, 0, 255).astype(np.uint8)


def run_robustness_test():
    print("=" * 85)
    print("TASK 5: ROBUSTNESS & DEGRADATION STRESS TEST (HELD-OUT VALIDATION TRACKS)")
    print("=" * 85)

    X, y, meta = load_cached_dataset()
    filenames = meta["filenames"]

    # Extract track groups
    groups = []
    for fn in filenames:
        p = pathlib.Path(fn)
        parts = p.stem.split("_")
        if len(parts) >= 2:
            cls_part = p.parent.name if p.parent.name.isdigit() else parts[0]
            groups.append(f"{cls_part}_{parts[1]}")
        else:
            groups.append(p.stem)
    groups = np.array(groups)

    # Use fold 1 of StratifiedGroupKFold for validation
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, val_idx = next(sgkf.split(X, y, groups))

    # Load augmented data for training fold
    aug_data = joblib.load(PROJECT_ROOT / "data_cache" / "augmented_features_task3.joblib")
    aug_mask = np.isin(aug_data["parent_indices"], tr_idx)
    X_tr = np.vstack([X[tr_idx], aug_data["X_aug"][aug_mask]])
    y_tr = np.hstack([y[tr_idx], aug_data["y_aug"][aug_mask]])

    print(f"Training unified model on Fold 1 ({len(y_tr)} train samples)...")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformer()),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42))
            ],
            voting="soft"
        ))
    ])
    pipe.fit(X_tr, y_tr)
    print("-> Model fitted successfully.")

    # Clean baseline on validation set
    X_val_clean = X[val_idx]
    y_val = y[val_idx]
    val_files = [filenames[i] for i in val_idx]

    clean_preds = pipe.predict(X_val_clean)
    clean_acc = accuracy_score(y_val, clean_preds)
    clean_wf1 = f1_score(y_val, clean_preds, average="weighted")
    print(f"\n[BASELINE CLEAN] Validation (1,392 samples): Acc={clean_acc*100:.2f}% | Weighted-F1={clean_wf1:.4f}")

    # Test each degradation on a sample of 300 validation images (for fast turnaround)
    sample_indices = np.random.RandomState(42).choice(len(val_files), size=350, replace=False)
    sub_files = [val_files[i] for i in sample_indices]
    sub_y = y_val[sample_indices]

    # Pre-extract clean features for the sample to confirm baseline
    sub_X_clean = X_val_clean[sample_indices]
    sub_clean_preds = pipe.predict(sub_X_clean)
    sub_clean_acc = accuracy_score(sub_y, sub_clean_preds)
    sub_clean_wf1 = f1_score(sub_y, sub_clean_preds, average="weighted")

    corruptions = [
        ("Extra Gaussian Blur (ksize=5, sigma=1.2)", apply_blur),
        ("Severe Darkening (Gamma=1.8)", apply_darkening),
        ("Sunlight Glare / Washout (+50 intensity)", apply_glare),
    ]

    print("\n" + "-" * 85)
    print(f"{'Condition':<42} | {'Accuracy':<10} | {'Weighted F1':<13} | {'Acc Retention':<13}")
    print("-" * 85)
    print(f"{'Clean Held-Out Signs (Baseline)':<42} | {sub_clean_acc*100:5.2f}%     | {sub_clean_wf1:6.4f}        | 100.0% (Ref)")

    for name, transform_fn in corruptions:
        feat_list = []
        for fn in sub_files:
            bgr = cv2.imread(fn)
            if bgr is None:
                bgr = np.zeros((48, 48, 3), dtype=np.uint8)
            degraded_bgr = transform_fn(bgr)
            prep = preprocess_image(degraded_bgr)
            f = extract_features_10groups(prep)
            feat_list.append(f)
        X_deg = np.array(feat_list, dtype=np.float32)

        deg_preds = pipe.predict(X_deg)
        deg_acc = accuracy_score(sub_y, deg_preds)
        deg_wf1 = f1_score(sub_y, deg_preds, average="weighted")
        retention = (deg_acc / sub_clean_acc) * 100.0

        print(f"{name:<42} | {deg_acc*100:5.2f}%     | {deg_wf1:6.4f}        | {retention:5.1f}%")

    print("-" * 85)
    print("=" * 85)


if __name__ == "__main__":
    run_robustness_test()
