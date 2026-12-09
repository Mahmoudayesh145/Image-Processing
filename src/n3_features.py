"""N3 left-digit descriptors (372 dims) — Round 2 Step 2 feature group.

Ported verbatim from the research extraction script
(scripts/r2_step2_feats.py, function `n3_feats`) that produced the
training/test N3 matrices this model was fitted and scored with.

Input: a sanitized BGR image (uint8) as returned by
src.sanitize.load_and_sanitize_image (for training rows: the augmented
image produced by src.augment's apply_* functions).

Method: resize to 64x64, crop the left-digit region (x 18-52%,
y 25-75%), upscale the crop to 48x48 with INTER_CUBIC; then
  - small-cell HOG (12 px cells, 9 orientations, L2-Hys, transform_sqrt)
    on the CLAHE-equalised grey crop  -> 324 dims
  - horizontal + vertical projection profiles of the Otsu-binarised
    crop, downsampled 48 -> 24 each   ->  48 dims
Total: 372 dims, float32.
"""
import cv2
import numpy as np
from skimage.feature import hog as sk_hog

cv2.setNumThreads(1)


def n3_feats(im):
    im64 = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
    crop = im64[int(0.25 * 64):int(0.75 * 64), int(0.18 * 64):int(0.52 * 64)]
    up = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    L = clahe.apply(gray)
    h = sk_hog(L, orientations=9, pixels_per_cell=(12, 12),
               cells_per_block=(2, 2), block_norm="L2-Hys",
               transform_sqrt=True, feature_vector=True).astype(np.float32)
    _, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hp = bw.mean(axis=0).astype(np.float32)  # 48 -> downsample 24
    vp = bw.mean(axis=1).astype(np.float32)
    hp = hp.reshape(24, 2).mean(axis=1)
    vp = vp.reshape(24, 2).mean(axis=1)
    return np.concatenate([h, hp, vp]).astype(np.float32)


N3_DIM = 372
