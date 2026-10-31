"""
model3/train_model.py
================================================================================
Final Model Training & Export for Model 3 (2,292 Dims).
Trains the champion unified Pipeline on 100% of training data + realistic augmentations.
Saves artifact to:
  - model3/model3.joblib
"""

import pathlib
import sys
import time
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model3.augment_dataset import AUG_CACHE_FILE
from model3.cache_dataset import load_cached_dataset
from model3.features import GroupScaleTransformerM3

MODEL3_PATH = PROJECT_ROOT / "model3" / "model3.joblib"


def build_model3_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformerM3()),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42))
            ],
            voting="soft",
            weights=[1, 1]
        ))
    ])


def train_and_export_model3():
    print("=" * 85)
    print("TRAINING MODEL 3 (100% OF DATASET + AUGMENTATIONS -> 2,292 DIMS)")
    print("=" * 85)

    X_orig, y_orig, meta = load_cached_dataset()
    print(f"Loaded {len(y_orig)} original training samples.")

    aug_payload = joblib.load(AUG_CACHE_FILE)
    X_aug = aug_payload["X_aug"]
    y_aug = aug_payload["y_aug"]
    print(f"Loaded {len(y_aug)} realistic augmentations.")

    X_total = np.vstack([X_orig, X_aug])
    y_total = np.hstack([y_orig, y_aug])
    print(f"Total Training Matrix: {X_total.shape} across {len(np.unique(y_total))} classes.")

    print("\nFitting Model 3 Pipeline...")
    t0 = time.time()
    pipe = build_model3_pipeline()
    pipe.fit(X_total, y_total)
    train_time = time.time() - t0
    print(f"Model 3 successfully fitted in {train_time:.1f}s!")

    # Verify train score
    train_acc = pipe.score(X_orig, y_orig)
    print(f"Training Accuracy on pure original samples: {train_acc*100:.2f}%")

    MODEL3_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL3_PATH, compress=3)
    print(f"[EXPORT] Saved Model 3 to: {MODEL3_PATH} ({MODEL3_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print("=" * 85)
    return pipe


if __name__ == "__main__":
    train_and_export_model3()

