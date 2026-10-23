"""
train.py — Model training and validation pipeline.

Usage:
    python train.py --data-dir "F:/M3.1/image/P/Training Set" --output-model "model.joblib"
"""

import argparse
import os
import pathlib
import sys
import time
import joblib
import numpy as np

# Ensure local package imports work cleanly
ROOT_DIR = pathlib.Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from src.features import extract_features
from src.utils import read_image_safe, calculate_metrics


def load_dataset(data_dir: pathlib.Path):
    """
    Loads all training images across classes 0 to 4 and extracts feature vectors.
    """
    X = []
    y = []
    class_dirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    class_dirs.sort(key=lambda d: int(d.name))

    print(f"Found {len(class_dirs)} class folders in {data_dir}")
    t0 = time.time()

    for c_dir in class_dirs:
        class_label = int(c_dir.name)
        png_files = [f for f in c_dir.iterdir() if f.is_file() and f.name.lower().endswith(".png")]
        print(f"  Class {class_label}: processing {len(png_files)} images...")
        for p in png_files:
            img = read_image_safe(p)
            if img is not None:
                feat = extract_features(img)
                X.append(feat)
                y.append(class_label)

    print(f"Feature extraction finished in {time.time() - t0:.2f}s!")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def train_and_evaluate(data_dir: str, output_model: str, run_cv: bool = True):
    data_path = pathlib.Path(data_dir)
    assert data_path.is_dir(), f"Training data directory not found: {data_path}"

    X, y = load_dataset(data_path)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    if run_cv:
        print("\n--- Running 5-Fold Stratified Cross-Validation ---")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_cv_preds = np.zeros_like(y)

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_idx])
            X_va = scaler.transform(X[val_idx])

            # LinearSVC with balanced class weights to protect the minority Class 0
            # dual=False is recommended when n_samples > n_features for faster convergence
            clf = LinearSVC(C=0.1, class_weight="balanced", random_state=42, dual=False, max_iter=2000)
            clf.fit(X_tr, y[train_idx])
            y_cv_preds[val_idx] = clf.predict(X_va)

        metrics = calculate_metrics(y, y_cv_preds)
        print(f"Cross-Validation Accuracy: {metrics['accuracy']:.4f}")
        print(f"Cross-Validation Weighted F1-Score: {metrics['weighted_f1']:.4f}")
        print("\nClassification Report:\n", metrics["report"])
        print("Confusion Matrix:\n", metrics["confusion_matrix"])

    # Fit final pipeline on 100% of data
    print("\n--- Training Final Production Model ---")
    final_scaler = StandardScaler()
    X_scaled = final_scaler.fit_transform(X)

    final_clf = LinearSVC(C=0.1, class_weight="balanced", random_state=42, dual=False, max_iter=3000)
    final_clf.fit(X_scaled, y)

    pipeline = {
        "scaler": final_scaler,
        "classifier": final_clf,
        "metadata": {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "num_samples": len(y),
            "feature_dim": X.shape[1],
        }
    }

    joblib.dump(pipeline, output_model)
    print(f"Model successfully saved to: {output_model}")


def main():
    parser = argparse.ArgumentParser(description="Train traffic sign classifier.")
    parser.add_argument("--data-dir", default="../Training Set", help="Path to Training Set folder")
    parser.add_argument("--output-model", default="model.joblib", help="Output path for model file")
    parser.add_argument("--no-cv", action="store_true", help="Skip cross-validation to train faster")
    args = parser.parse_args()

    train_and_evaluate(args.data_dir, args.output_model, run_cv=not args.no_cv)


if __name__ == "__main__":
    main()
