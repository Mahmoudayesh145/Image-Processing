"""
train.py — Final Competition Edition:
- Signed Square-Root (Hellinger/RootHOG) Feature Mapping
- High-Variance PCA Subspaces (1100 Full + 650 Inner) -> ~30-42 MB model.zip
- Multi-Scale RBF + Poly-2 + Quadratic/Linear Discriminant + ExtraTrees Ensemble
- Float16 Disk Quantization
"""

import argparse
import time
import warnings
import zipfile
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.config import RANDOM_SEED, CLASS_NAMES
from src.utils import load_training_dataset
from src.augmentation import augment_image
from src.features import extract_features_from_image

warnings.filterwarnings("ignore")

# Tail features: Inner_HOG (900) + Color (116) + Semantic (32) + Left_Digit_HOG & Zoning (567) = 1615
INNER_FEATURE_TAIL_DIM = 1615


def apply_hellinger_power_law(X: np.ndarray) -> np.ndarray:
    """
    Applies signed square-root power normalization: sign(x) * sqrt(|x| + 1e-8).
    Turns Euclidean distance in SVM/PCA into the Hellinger kernel, dampening glare/border outliers.
    """
    return np.sign(X) * np.sqrt(np.abs(X) + 1e-8)


class LightweightSoftVotingEnsemble:
    """Compact soft-voting ensemble wrapper without duplicate model storage."""

    def __init__(self, estimators: list, weights: list):
        self.estimators = estimators
        self.weights = np.array(weights, dtype=np.float64)
        self.weights /= np.sum(self.weights)

    def fit(self, X: np.ndarray, y: np.ndarray):
        for _, est in self.estimators:
            est.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        total_probs = None
        for w, (_, est) in zip(self.weights, self.estimators):
            p = est.predict_proba(X)
            if total_probs is None:
                total_probs = w * p
            else:
                total_probs += w * p
        return total_probs


class TrafficSignPipelineModel:
    """
    Self-contained inference wrapper stored inside `model.zip` (~30-42 MB).
    """

    def __init__(
        self,
        scaler: StandardScaler,
        pca_full: PCA,
        pca_inner: PCA,
        centroids: np.ndarray,
        main_ensemble: LightweightSoftVotingEnsemble,
        specialist_01_inner: LightweightSoftVotingEnsemble = None,
        specialist_12: LightweightSoftVotingEnsemble = None,
        w_spec_01: float = 0.48,
        w_spec_12: float = 0.42,
    ):
        self.scaler = scaler
        self.pca_full = pca_full
        self.pca_inner = pca_inner
        self.centroids = centroids
        self.main_ensemble = main_ensemble
        self.specialist_01_inner = specialist_01_inner
        self.specialist_12 = specialist_12
        self.w_spec_01 = w_spec_01
        self.w_spec_12 = w_spec_12
        self._is_compressed = False

    def compress_for_disk(self):
        """Quantizes float64 matrices to float16 on disk to keep model.zip ~30-42 MB."""
        self.scaler.mean_ = self.scaler.mean_.astype(np.float16)
        self.scaler.scale_ = self.scaler.scale_.astype(np.float16)
        self.pca_full.components_ = self.pca_full.components_.astype(np.float16)
        self.pca_full.mean_ = self.pca_full.mean_.astype(np.float16)
        self.pca_inner.components_ = self.pca_inner.components_.astype(np.float16)
        self.pca_inner.mean_ = self.pca_inner.mean_.astype(np.float16)
        self.centroids = self.centroids.astype(np.float16)

        for ens in (self.main_ensemble, self.specialist_01_inner, self.specialist_12):
            if ens is None:
                continue
            for _, est in ens.estimators:
                if hasattr(est, "support_vectors_"):
                    est.support_vectors_ = est.support_vectors_.astype(np.float16)
                    est._dual_coef_ = est._dual_coef_.astype(np.float16)
        self._is_compressed = True
        return self

    def _ensure_decompressed(self):
        """Restores float64 precision in RAM once when loaded by predict.py."""
        if not getattr(self, "_is_compressed", False):
            return
        self.scaler.mean_ = self.scaler.mean_.astype(np.float64)
        self.scaler.scale_ = self.scaler.scale_.astype(np.float64)
        self.pca_full.components_ = self.pca_full.components_.astype(np.float64)
        self.pca_full.mean_ = self.pca_full.mean_.astype(np.float64)
        self.pca_inner.components_ = self.pca_inner.components_.astype(np.float64)
        self.pca_inner.mean_ = self.pca_inner.mean_.astype(np.float64)
        self.centroids = self.centroids.astype(np.float64)

        for ens in (self.main_ensemble, self.specialist_01_inner, self.specialist_12):
            if ens is None:
                continue
            for _, est in ens.estimators:
                if hasattr(est, "support_vectors_"):
                    est.support_vectors_ = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
                    est._dual_coef_ = np.ascontiguousarray(est._dual_coef_, dtype=np.float64)
                    est.dual_coef_ = est._dual_coef_
        self._is_compressed = False

    def _compute_prototype_features(self, X_scaled: np.ndarray) -> np.ndarray:
        x_norms = np.linalg.norm(X_scaled, axis=1, keepdims=True) + 1e-8
        c_norms = np.linalg.norm(self.centroids, axis=1, keepdims=True).T + 1e-8
        cos_sim = (X_scaled @ self.centroids.T) / (x_norms * c_norms)

        X_in = X_scaled[:, -INNER_FEATURE_TAIL_DIM:]
        C_in = self.centroids[:, -INNER_FEATURE_TAIL_DIM:]
        xin_norms = np.linalg.norm(X_in, axis=1, keepdims=True) + 1e-8
        cin_norms = np.linalg.norm(C_in, axis=1, keepdims=True).T + 1e-8
        cos_sim_in = (X_in @ C_in.T) / (xin_norms * cin_norms)

        diff_01 = (cos_sim_in[:, 0] - cos_sim_in[:, 1]).reshape(-1, 1) * 5.0
        diff_12 = (cos_sim_in[:, 1] - cos_sim_in[:, 2]).reshape(-1, 1) * 5.0
        return np.hstack([cos_sim * 3.0, cos_sim_in * 4.0, diff_01, diff_12])

    def _transform_full(self, X_scaled: np.ndarray) -> np.ndarray:
        proto = self._compute_prototype_features(X_scaled)
        X_pca = self.pca_full.transform(X_scaled)
        return np.hstack([X_pca, proto]).astype(np.float64)

    def _transform_inner(self, X_scaled: np.ndarray) -> np.ndarray:
        proto = self._compute_prototype_features(X_scaled)
        X_in_pca = self.pca_inner.transform(X_scaled[:, -INNER_FEATURE_TAIL_DIM:])
        return np.hstack([X_in_pca, proto]).astype(np.float64)

    def predict_proba_from_raw(self, X_raw: np.ndarray) -> np.ndarray:
        """Returns refined 5-class probability distribution (supports Test-Time Augmentation!)."""
        self._ensure_decompressed()
        X_hellinger = apply_hellinger_power_law(X_raw.astype(np.float64))
        X_scaled = self.scaler.transform(X_hellinger)
        X_feat = self._transform_full(X_scaled)

        probs = self.main_ensemble.predict_proba(X_feat).copy()
        preds = np.argmax(probs, axis=1)

        # Stage 2A: Resolve Class 1 ('30') vs Class 2 ('No Heavy Trucks')
        if self.specialist_12 is not None:
            p1 = probs[:, 1]
            p2 = probs[:, 2]
            mask_12 = np.isin(preds, [1, 2]) & (np.abs(p1 - p2) < 0.45)
            if np.any(mask_12):
                X_sub12 = X_feat[mask_12]
                spec12_probs = self.specialist_12.predict_proba(X_sub12)
                main_p12 = probs[mask_12][:, [1, 2]]
                main_p12_sum = np.sum(main_p12, axis=1, keepdims=True) + 1e-8
                main_p12_norm = main_p12 / main_p12_sum

                blended_12 = (1.0 - self.w_spec_12) * main_p12_norm + self.w_spec_12 * spec12_probs
                probs[mask_12, 1] = blended_12[:, 0] * main_p12_sum[:, 0]
                probs[mask_12, 2] = blended_12[:, 1] * main_p12_sum[:, 0]
                preds = np.argmax(probs, axis=1)

        # Stage 2B: Resolve Hard Pair Class 0 ('20') vs Class 1 ('30')
        if self.specialist_01_inner is not None:
            p0 = probs[:, 0]
            p1 = probs[:, 1]
            mask_01 = np.isin(preds, [0, 1]) & (np.abs(p0 - p1) < 0.55)
            if np.any(mask_01):
                X_sub01_inner = self._transform_inner(X_scaled[mask_01])
                spec01_probs = self.specialist_01_inner.predict_proba(X_sub01_inner)

                main_p01 = probs[mask_01][:, :2]
                main_p01_sum = np.sum(main_p01, axis=1, keepdims=True) + 1e-8
                main_p01_norm = main_p01 / main_p01_sum

                blended_01 = (1.0 - self.w_spec_01) * main_p01_norm + self.w_spec_01 * spec01_probs
                probs[mask_01, 0] = blended_01[:, 0] * main_p01_sum[:, 0]
                probs[mask_01, 1] = blended_01[:, 1] * main_p01_sum[:, 0]

        return probs

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        probs = self.predict_proba_from_raw(X_raw)
        preds = np.argmax(probs, axis=1)
        return np.array([str(int(c)) for c in preds], dtype=object)


def build_main_ensemble(seed: int = RANDOM_SEED) -> LightweightSoftVotingEnsemble:
    svm_rbf_hi = SVC(
        C=12.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        cache_size=1000,
        random_state=seed,
    )

    svm_rbf_mid = SVC(
        C=4.5,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        cache_size=1000,
        random_state=seed + 1,
    )

    svm_poly2 = SVC(
        C=5.0,
        kernel="poly",
        degree=2,
        gamma="scale",
        coef0=1.0,
        class_weight="balanced",
        probability=True,
        cache_size=1000,
        random_state=seed + 2,
    )

    et = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=16,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )

    lda = LinearDiscriminantAnalysis(
        solver="lsqr",
        shrinkage="auto",
    )

    estimators = [
        ("svm_rbf_hi", svm_rbf_hi),
        ("svm_rbf_mid", svm_rbf_mid),
        ("svm_poly2", svm_poly2),
        ("et", et),
        ("lda", lda),
    ]
    weights = [3.5, 2.0, 2.0, 1.2, 0.8]
    return LightweightSoftVotingEnsemble(estimators=estimators, weights=weights)


def build_specialist_01_inner(seed: int = RANDOM_SEED) -> LightweightSoftVotingEnsemble:
    svm_in_rbf = SVC(
        C=8.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        cache_size=500,
        random_state=seed + 10,
    )
    svm_in_poly = SVC(
        C=4.0,
        kernel="poly",
        degree=2,
        gamma="scale",
        coef0=1.0,
        class_weight="balanced",
        probability=True,
        cache_size=500,
        random_state=seed + 11,
    )
    et_in = ExtraTreesClassifier(
        n_estimators=130,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed + 10,
        n_jobs=-1,
    )
    return LightweightSoftVotingEnsemble(
        estimators=[("rbf", svm_in_rbf), ("poly", svm_in_poly), ("et", et_in)],
        weights=[2.5, 1.5, 1.0],
    )


def build_specialist_12(seed: int = RANDOM_SEED) -> LightweightSoftVotingEnsemble:
    svm_12_rbf = SVC(
        C=10.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        cache_size=500,
        random_state=seed + 20,
    )
    svm_12_poly = SVC(
        C=5.0,
        kernel="poly",
        degree=2,
        gamma="scale",
        coef0=1.0,
        class_weight="balanced",
        probability=True,
        cache_size=500,
        random_state=seed + 21,
    )
    et_12 = ExtraTreesClassifier(
        n_estimators=130,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed + 20,
        n_jobs=-1,
    )
    return LightweightSoftVotingEnsemble(
        estimators=[("rbf12", svm_12_rbf), ("poly12", svm_12_poly), ("et12", et_12)],
        weights=[2.5, 1.5, 1.0],
    )


def augment_training_split(
    images: list,
    labels: np.ndarray,
    target_min_count: int = 650,
    seed: int = RANDOM_SEED,
):
    rng = np.random.default_rng(seed)
    counts = Counter(labels)

    aug_images = list(images)
    aug_labels = list(labels)

    for c, count in sorted(counts.items()):
        if count >= target_min_count:
            continue
        needed = target_min_count - count
        class_indices = [i for i, lbl in enumerate(labels) if lbl == c]
        for _ in range(needed):
            idx = int(rng.choice(class_indices))
            new_img = augment_image(images[idx], int(c), rng)
            aug_images.append(new_img)
            aug_labels.append(int(c))

    return aug_images, np.array(aug_labels, dtype=np.int64)


def extract_feature_matrix(images: list, desc: str = "Extracting features") -> np.ndarray:
    t0 = time.time()
    feats = [extract_features_from_image(img) for img in images]
    X = np.vstack(feats).astype(np.float32)
    print(f"[{desc}] Matrix shape: {X.shape} ({time.time() - t0:.1f}s)")
    return X


def fit_pipeline_on_split(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> TrafficSignPipelineModel:
    # 1. Apply Hellinger power-law normalization before StandardScaler
    X_hellinger = apply_hellinger_power_law(X_train.astype(np.float64))

    scaler = StandardScaler(with_std=True)
    X_train_scaled = scaler.fit_transform(X_hellinger)

    centroids = np.vstack([
        X_train_scaled[y_train == c].mean(axis=0) for c in sorted(CLASS_NAMES.keys())
    ]).astype(np.float64)

    # 2. High-capacity PCA subspaces (1100 dims for full, 650 dims for inner ROI)
    # Preserves >99.8% variance while keeping float16 model.zip ~30-42 MB!
    n_full = min(1100, X_train_scaled.shape[0] - 1, X_train_scaled.shape[1])
    pca_full = PCA(n_components=n_full, random_state=seed)
    pca_full.fit(X_train_scaled)

    n_inner = min(650, X_train_scaled.shape[0] - 1, INNER_FEATURE_TAIL_DIM)
    pca_inner = PCA(n_components=n_inner, random_state=seed)
    pca_inner.fit(X_train_scaled[:, -INNER_FEATURE_TAIL_DIM:])

    wrapper = TrafficSignPipelineModel(
        scaler=scaler,
        pca_full=pca_full,
        pca_inner=pca_inner,
        centroids=centroids,
        main_ensemble=None,
    )

    X_train_feat = wrapper._transform_full(X_train_scaled)

    main_ens = build_main_ensemble(seed=seed)
    main_ens.fit(X_train_feat, y_train)

    # Fit 0-vs-1 Inner-Only specialist
    mask_01 = np.isin(y_train, [0, 1])
    X_01_inner = wrapper._transform_inner(X_train_scaled[mask_01])
    y_01 = y_train[mask_01]

    spec_01_inner = build_specialist_01_inner(seed=seed)
    spec_01_inner.fit(X_01_inner, y_01)

    # Fit 1-vs-2 specialist
    mask_12 = np.isin(y_train, [1, 2])
    X_12 = X_train_feat[mask_12]
    y_12 = y_train[mask_12]

    spec_12 = build_specialist_12(seed=seed)
    spec_12.fit(X_12, y_12)

    wrapper.main_ensemble = main_ens
    wrapper.specialist_01_inner = spec_01_inner
    wrapper.specialist_12 = spec_12
    return wrapper


def run_cross_validation(images: list, labels: np.ndarray, n_splits: int = 5):
    print("\n" + "=" * 72)
    print(f"RUNNING {n_splits}-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 72)

    X_base = extract_feature_matrix(images, desc="Base Dataset Features")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    split_iter = list(splitter.split(X_base, labels))

    oof_preds = np.zeros_like(labels)
    fold_f1s = []
    fold_accs = []

    for fold_idx, (train_idx, val_idx) in enumerate(split_iter, start=1):
        t_fold = time.time()
        train_imgs = [images[i] for i in train_idx]
        train_lbls = labels[train_idx]

        aug_imgs, aug_lbls = augment_training_split(
            train_imgs, train_lbls, target_min_count=650, seed=RANDOM_SEED + fold_idx
        )
        n_orig = len(train_imgs)
        if len(aug_imgs) > n_orig:
            X_aug_only = extract_feature_matrix(
                aug_imgs[n_orig:], desc=f"Fold {fold_idx} Augmented Minority Samples"
            )
            X_train = np.vstack([X_base[train_idx], X_aug_only])
        else:
            X_train = X_base[train_idx]

        y_train = aug_lbls
        X_val = X_base[val_idx]
        y_val = labels[val_idx]

        pipeline_model = fit_pipeline_on_split(X_train, y_train, seed=RANDOM_SEED + fold_idx)
        val_preds = pipeline_model.predict(X_val).astype(np.int64)
        oof_preds[val_idx] = val_preds

        acc = accuracy_score(y_val, val_preds)
        wf1 = f1_score(y_val, val_preds, average="weighted")
        mf1 = f1_score(y_val, val_preds, average="macro")
        fold_accs.append(acc)
        fold_f1s.append(wf1)
        print(
            f"-> Fold {fold_idx}/{n_splits}: Accuracy = {acc*100:.2f}% | "
            f"Weighted F1 = {wf1*100:.2f}% | Macro F1 = {mf1*100:.2f}% "
            f"({time.time() - t_fold:.1f}s)"
        )

    overall_acc = accuracy_score(labels, oof_preds)
    overall_wf1 = f1_score(labels, oof_preds, average="weighted")
    overall_mf1 = f1_score(labels, oof_preds, average="macro")

    print("\n" + "-" * 72)
    print(f"OUT-OF-FOLD OVERALL ACCURACY    : {overall_acc*100:.2f}% (+/- {np.std(fold_accs)*100:.2f}%)")
    print(f"OUT-OF-FOLD WEIGHTED F1 (GRADER): {overall_wf1*100:.2f}% (+/- {np.std(fold_f1s)*100:.2f}%)")
    print(f"OUT-OF-FOLD MACRO F1            : {overall_mf1*100:.2f}%")
    print("-" * 72)
    print("\nPer-Class Classification Report (Ready for Technical Report):")
    target_names = [f"Class {k} ({CLASS_NAMES[k]})" for k in sorted(CLASS_NAMES.keys())]
    print(classification_report(labels, oof_preds, target_names=target_names, digits=4))
    print("Confusion Matrix (Rows = True, Cols = Predicted):")
    print(confusion_matrix(labels, oof_preds))
    return X_base


def train_and_export_final_model(images: list, labels: np.ndarray, X_base: np.ndarray, output_zip: str):
    print("\n" + "=" * 72)
    print("TRAINING FINAL PRODUCTION MODEL ON 100% OF DATASET")
    print("=" * 72)

    aug_imgs, aug_lbls = augment_training_split(
        images, labels, target_min_count=750, seed=RANDOM_SEED
    )
    n_orig = len(images)
    if len(aug_imgs) > n_orig:
        X_aug_only = extract_feature_matrix(
            aug_imgs[n_orig:], desc="Final Model Minority Augmentation"
        )
        X_full = np.vstack([X_base, X_aug_only])
    else:
        X_full = X_base

    y_full = aug_lbls
    final_model = fit_pipeline_on_split(X_full, y_full, seed=RANDOM_SEED)

    # Quantize SVM support vectors and PCA matrices to float16 before saving!
    final_model.compress_for_disk()

    joblib_path = Path("trained_pipeline.joblib")
    joblib.dump(final_model, joblib_path, compress=6)

    zip_path = Path(output_zip)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(joblib_path, arcname="trained_pipeline.joblib")

    joblib_path.unlink(missing_ok=True)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"-> Successfully exported compressed model archive: {zip_path.resolve()} ({size_mb:.2f} MB)")    


def main():
    ap = argparse.ArgumentParser(description="Train Traffic Sign Recognition Pipeline")
    ap.add_argument(
        "--data-dir",
        default="Training Set",
        help="Path to Training Set directory containing 0..4 folders (default: 'Training Set')",
    )
    ap.add_argument("--output-zip", default="model.zip", help="Output model.zip path at repo root")
    ap.add_argument("--skip-cv", action="store_true", help="Skip 5-fold CV and train final model directly")
    args = ap.parse_args()

    images, labels, _, _ = load_training_dataset(args.data_dir, deduplicate=True)
    if not args.skip_cv:
        X_base = run_cross_validation(images, labels, n_splits=5)
    else:
        X_base = extract_feature_matrix(images, desc="Full Dataset Features")

    train_and_export_final_model(images, labels, X_base, args.output_zip)


if __name__ == "__main__":
    main()