"""
predict.py — Autograder Entry Point with Fast Confidence-Gated Test-Time Augmentation (TTA).

Strictly enforces Section 5 of the Project Brief:
1. CLI arguments: `--input-dir <path>` and `--output-csv <path>`
2. Input filtering: ONLY processes files ending in `.png` (case-insensitive).
3. Deterministic execution: Fixed sorting and deterministic multi-view inference.
4. Fault tolerance: Never crashes on a single bad image.
"""

import argparse
import pathlib
import sys
import tempfile
import zipfile

import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from src.features import extract_features_from_image
from train import (
    CalibratedHoldoutPipelineModel,
    apply_hellinger_power_law,
)

setattr(sys.modules["__main__"], "CalibratedHoldoutPipelineModel", CalibratedHoldoutPipelineModel)

def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Extracts the full multi-modal feature vector for `model.predict()`."""
    return extract_features_from_image(img)


def generate_tta_views(img_bgr: np.ndarray) -> list:
    """
    Generates 2 additional deterministic views for ambiguous test images:
    1. 94% center crop (reduces outer background clutter).
    2. Slight +3 degree rotation (compensates for tilted camera capture).
    """
    h, w = img_bgr.shape[:2]

    # View 2: 94% center zoom crop
    dy = max(1, int(h * 0.03))
    dx = max(1, int(w * 0.03))
    cropped = img_bgr[dy : h - dy, dx : w - dx]
    if cropped.size == 0:
        cropped = img_bgr

    # View 3: -3 deg and +3 deg gentle rotation
    M_pos = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 3.5, 1.0)
    rot_pos = cv2.warpAffine(img_bgr, M_pos, (w, h), borderMode=cv2.BORDER_REPLICATE)

    M_neg = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -3.5, 1.0)
    rot_neg = cv2.warpAffine(img_bgr, M_neg, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return [cropped, rot_pos, rot_neg]



def predict_single_image(model: CalibratedHoldoutPipelineModel, img_bgr: np.ndarray) -> str:
    """
    Fast confidence-gated Test-Time Augmentation (TTA):
    - Computes base prediction first.
    - If confidence < 0.85 (blurry or borderline image), blends probabilities across
      center-crop and +/-3.5 deg rotation views.
    """
    feat0 = np.asarray(preprocess_image(img_bgr), dtype=np.float32).reshape(1, -1)
    if not hasattr(model, "predict_proba_from_raw"):
        return str(model.predict(feat0)[0]).strip()

    probs0 = model.predict_proba_from_raw(feat0)
    if float(np.max(probs0)) >= 0.85:
        return str(int(np.argmax(probs0[0])))

    # Ambiguous image: evaluate deterministic TTA views
    tta_imgs = generate_tta_views(img_bgr)
    tta_feats = np.vstack([preprocess_image(v) for v in tta_imgs]).astype(np.float32)
    probs_tta = model.predict_proba_from_raw(tta_feats)

    blended = (
        0.55 * probs0[0]
        + 0.20 * probs_tta[0]
        + 0.125 * probs_tta[1]
        + 0.125 * probs_tta[2]
    )
    return str(int(np.argmax(blended)))


def load_model():
    """Loads the trained model from `model.zip` at the repository root."""
    zipped = SCRIPT_DIR / "model.zip"
    assert zipped.is_file(), f"model.zip not found at {zipped}"
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(tmp)
        root = pathlib.Path(tmp)
        cands = [
            p for p in root.rglob("*")
            if p.is_file()
            and p.suffix in (".joblib", ".pkl", ".pickle")
            and "__MACOSX" not in p.parts
        ]
        assert cands, "No model file (.joblib/.pkl/.pickle) found inside model.zip"
        cands.sort(key=lambda p: (len(p.parts), p.name))
        return joblib.load(str(cands[0]))


def main():
    ap = argparse.ArgumentParser(description="predict images -> predictions.csv")
    ap.add_argument("--input-dir", required=True, help="folder with the test images to classify")
    ap.add_argument("--output-csv", required=True, help="path of the predictions.csv you write (file_name,class)")
    args = ap.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"input dir not found: {in_dir}"

    model = load_model()

    # Section 5.5 Rule: ONLY process files whose names end in .png, ignore everything else!
    files = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.name.lower().endswith(".png")
    )

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for p in files:
            try:
                data = np.fromfile(str(p), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is None:
                    f.write(f"{p.name},1\n")
                    continue
                lbl = predict_single_image(model, img)
                f.write(f"{p.name},{lbl}\n")
            except Exception:
                f.write(f"{p.name},1\n")

    print(f"predict.py wrote predictions for {len(files)} .png images -> {args.output_csv}")


if __name__ == "__main__":
    main()