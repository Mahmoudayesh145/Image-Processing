"""
predict.py — Traffic Sign Recognition Prediction Pipeline
==========================================================
Submission Entry Point for Autograder (CPU only, Python 3.13, zero-crash).

Accepts CLI arguments:
    python predict.py --input-dir <path to test images> --output-csv predictions.csv

Writes predictions.csv formatted as:
    file_name,class
"""

import argparse
import io
import pathlib
import sys
import tempfile
import zipfile

import cv2
import joblib
import numpy as np
from skimage.feature import hog

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
FALLBACK_CLASS = 1


def load_submission_bundle():
    """Loads the model bundle from model.zip at the repository root."""
    zip_path = SCRIPT_DIR / "model.zip"
    assert zip_path.is_file(), f"model.zip not found in {SCRIPT_DIR}"

    with zipfile.ZipFile(zip_path, "r") as zf:
        cands = [
            n for n in zf.namelist()
            if n.endswith(".joblib") and "__MACOSX" not in n
        ]
        assert cands, "No .joblib file found inside model.zip"
        with zf.open(cands[0]) as f:
            return joblib.load(f)


def sanitize_input_image(path: pathlib.Path):
    """Safely decodes an image to 3-channel uint8 BGR."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None

        # Convert bit-depth to uint8
        if img.dtype == np.uint16:
            img = (img / 256.0).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        # Convert channels to 3-channel BGR
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 3:
                pass
            else:
                return None
        else:
            return None

        if img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            return None
        return img
    except Exception:
        return None


def extract_features_single(img_bgr: np.ndarray, bundle: dict) -> tuple:
    """Extracts both primary multi-branch features and Branch F specialist features."""
    h_orig, w_orig = img_bgr.shape[:2]

    # --- Stage 2: Raw Quality Metrics ---
    hsv_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv_orig[:, :, 1]))
    mean_v = float(np.mean(hsv_orig[:, :, 2]))

    gray_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p5, p95 = np.percentile(gray_orig, [5, 95])
    contrast_spread = float(p95 - p5)

    lap_var = float(cv2.Laplacian(gray_orig, cv2.CV_64F).var())
    log_sharpness = float(np.log(max(lap_var, 1e-4)))
    log_size = float(np.log(max(min(h_orig, w_orig), 1)))

    raw_q = np.array([mean_v, mean_s, contrast_spread, log_sharpness, log_size], dtype=np.float32)
    q_thresh = bundle["quality_thresholds"]
    q_mean = np.array(q_thresh["scaler_mean"], dtype=np.float32)
    q_scale = np.array(q_thresh["scaler_scale"], dtype=np.float32)
    branch_E = (raw_q - q_mean) / np.maximum(q_scale, 1e-6)

    # --- Stage 6: Color Balance ---
    s6_cfg = bundle["s6_config"]
    s_mask = (hsv_orig[:, :, 1] <= s6_cfg["s_max"]) & (hsv_orig[:, :, 2] >= s6_cfg["v_min"])
    if np.count_nonzero(s_mask) >= 20:
        b_mean = np.mean(img_bgr[:, :, 0][s_mask])
        g_mean = np.mean(img_bgr[:, :, 1][s_mask])
        r_mean = np.mean(img_bgr[:, :, 2][s_mask])
        gray_tgt = (b_mean + g_mean + r_mean) / 3.0
        if gray_tgt >= 10.0:
            max_dev = max(abs(b_mean - gray_tgt), abs(g_mean - gray_tgt), abs(r_mean - gray_tgt)) / gray_tgt
            if max_dev >= 0.10:
                alpha = s6_cfg["alpha"]
                gb = float(np.clip(1.0 + alpha * ((gray_tgt / max(b_mean, 1.0)) - 1.0), 0.7, 1.4))
                gg = float(np.clip(1.0 + alpha * ((gray_tgt / max(g_mean, 1.0)) - 1.0), 0.7, 1.4))
                gr = float(np.clip(1.0 + alpha * ((gray_tgt / max(r_mean, 1.0)) - 1.0), 0.7, 1.4))
                balanced = img_bgr.astype(np.float32).copy()
                balanced[:, :, 0] *= gb
                balanced[:, :, 1] *= gg
                balanced[:, :, 2] *= gr
                img_bgr = np.clip(balanced, 0, 255).astype(np.uint8)

    # --- Stage 3: Resize to 64x64 ---
    interp = cv2.INTER_AREA if (h_orig >= 64 and w_orig >= 64) else cv2.INTER_LINEAR
    resized_64 = cv2.resize(img_bgr, (64, 64), interpolation=interp)

    # --- Stage 5: Illumination Normalization on Luminance ---
    lab = cv2.cvtColor(resized_64, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float32)

    # Percentile stretch [2, 98]
    p2, p98 = np.percentile(lum, [2, 98])
    if p98 > p2:
        lum = np.clip((lum - p2) * (255.0 / (p98 - p2)), 0, 255)

    # Adaptive Gamma
    cur_m = float(np.mean(lum))
    if abs(cur_m - 128.0) > 40.0 and 5.0 < cur_m < 250.0:
        gamma = float(np.clip(np.log(0.45) / np.log(cur_m / 255.0), 0.5, 2.0))
        lum = np.clip(255.0 * np.power(lum / 255.0, gamma), 0, 255)

    lum_uint8 = lum.astype(np.uint8)

    # Quality-gated CLAHE
    if contrast_spread < q_thresh["spread_40th"]:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        lum_uint8 = clahe.apply(lum_uint8)

    # --- Stage 8: Primary Branches ---
    # Branch A: Global HOG (1764)
    feat_A = hog(
        lum_uint8, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
        block_norm="L2-Hys", transform_sqrt=False, feature_vector=True
    ).astype(np.float32)

    # Branch A2: Inner-ROI HOG (324)
    margin = int(64 * 0.20)
    crop = lum_uint8[margin:64 - margin, margin:64 - margin]
    crop_32 = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    feat_A2 = hog(
        crop_32, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
        block_norm="L2-Hys", transform_sqrt=False, feature_vector=True
    ).astype(np.float32)

    # Branch C: Soft Color Grid (108)
    hsv_64 = cv2.cvtColor(resized_64, cv2.COLOR_BGR2HSV)
    lab_64 = cv2.cvtColor(resized_64, cv2.COLOR_BGR2LAB)
    a_grid = cv2.resize(lab_64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    b_grid = cv2.resize(lab_64[:, :, 2], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    s_grid = cv2.resize(hsv_64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    feat_C = np.concatenate([a_grid.ravel(), b_grid.ravel(), s_grid.ravel()]).astype(np.float32)

    # Branch D: Fixed-Geometry Concentric Cues (13)
    L_f = lab_64[:, :, 0].astype(np.float32)
    a_f = lab_64[:, :, 1].astype(np.float32)
    b_f = lab_64[:, :, 2].astype(np.float32)
    s_f = hsv_64[:, :, 1].astype(np.float32)

    y, x = np.ogrid[:64, :64]
    r = np.sqrt((x - 31.5) ** 2 + (y - 31.5) ** 2) / 32.0
    m_inner = (r < 0.55)
    m_ring = (r >= 0.70) & (r <= 0.95)
    m_corners = np.zeros((64, 64), dtype=bool)
    m_corners[:8, :8] = True
    m_corners[:8, -8:] = True
    m_corners[-8:, :8] = True
    m_corners[-8:, -8:] = True

    def z_stats(mask):
        return [
            float(np.mean(L_f[mask])) / 255.0,
            float(np.mean(a_f[mask])) / 255.0,
            float(np.mean(b_f[mask])) / 255.0,
            float(np.mean(s_f[mask])) / 255.0,
        ]

    feat_D = np.array(
        z_stats(m_inner) + z_stats(m_ring) + z_stats(m_corners) +
        [float(np.mean(L_f[m_corners]) / max(np.mean(L_f[m_inner]), 1.0))],
        dtype=np.float32
    )

    # Scale & Weight primary features
    scalers = bundle["scalers"]
    weights = bundle["weights"]
    s_A = scalers["A"].transform(feat_A.reshape(1, -1))[0] * weights["A"]
    s_A2 = scalers["A2"].transform(feat_A2.reshape(1, -1))[0] * weights["A2"]
    s_C = scalers["C"].transform(feat_C.reshape(1, -1))[0] * weights["C"]
    s_D = scalers["D"].transform(feat_D.reshape(1, -1))[0] * weights["D"]

    X_primary = np.hstack([s_A, s_A2, s_C, s_D, branch_E]).reshape(1, -1)

    # --- Branch F: Specialist 20-vs-30 Features ---
    left_half = crop_32[:, :16]
    hog_left = hog(
        left_half, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
        block_norm="L2-Hys", transform_sqrt=False, feature_vector=True
    ).astype(np.float32)

    hog_core = hog(
        crop_32, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
        block_norm="L2-Hys", transform_sqrt=False, feature_vector=True
    ).astype(np.float32)

    _, binary = cv2.threshold(crop_32, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary > 0).astype(np.float32)
    h_proj = np.sum(ink, axis=1) / 32.0
    v_proj = np.sum(ink, axis=0) / 32.0
    ink_left = ink[:, :16]
    h_proj_l = np.sum(ink_left, axis=1) / 16.0
    v_proj_l = np.sum(ink_left, axis=0) / 32.0

    feat_F = np.concatenate([hog_left, hog_core, h_proj, v_proj, h_proj_l, v_proj_l]).astype(np.float32)
    X_f = bundle["scaler_f"].transform(feat_F.reshape(1, -1))

    return X_primary, X_f


def main():
    ap = argparse.ArgumentParser(description="predict images -> predictions.csv")
    ap.add_argument("--input-dir", required=True, help="folder with test images (.png)")
    ap.add_argument("--output-csv", required=True, help="path to predictions.csv")
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"Input directory not found: {in_dir}"

    bundle = load_submission_bundle()
    primary_clf = bundle["primary_clf"]
    specialist_clf = bundle["specialist_clf"]
    alpha = bundle.get("alpha", 0.75)

    # Only process files whose names end in .png (case-insensitive) sorted by file name
    files = sorted([p for p in in_dir.iterdir() if p.is_file() and p.name.lower().endswith(".png")],
                   key=lambda p: p.name)

    out_path = pathlib.Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")

        for p in files:
            label = FALLBACK_CLASS
            try:
                img = sanitize_input_image(p)
                if img is not None:
                    X_prim, X_f = extract_features_single(img, bundle)
                    probs = primary_clf.predict_proba(X_prim)[0]
                    top_class = int(np.argmax(probs))

                    if top_class in (0, 1):
                        p0 = probs[0]
                        p1 = probs[1]
                        sum_01 = p0 + p1
                        p_A_0_given_01 = p0 / max(sum_01, 1e-6)
                        prob_spec_0 = specialist_clf.predict_proba(X_f)[0, 0]
                        p_blended_0 = alpha * prob_spec_0 + (1.0 - alpha) * p_A_0_given_01
                        label = 0 if p_blended_0 >= 0.50 else 1
                    else:
                        label = top_class
            except Exception:
                label = FALLBACK_CLASS

            f.write(f"{p.name},{label}\n")

    print(f"predict.py successfully wrote predictions for {len(files)} images -> {args.output_csv}")


if __name__ == "__main__":
    main()
