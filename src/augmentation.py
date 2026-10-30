"""
src/augmentation.py — Safe, label-preserving classical data augmentation.
CRITICAL RULE:
- NEVER horizontally flip Classes 0, 1, 2 ("20", "30", Truck become backwards!).
- Only small rotations, perspective jitter, brightness/contrast, and Gaussian blur.
"""

import cv2
import numpy as np


def augment_image(img_bgr: np.ndarray, label: int, rng: np.random.Generator) -> np.ndarray:
    """Generates one realistic augmented view of `img_bgr`."""
    h, w = img_bgr.shape[:2]
    aug = img_bgr.copy()

    # 1. Small rotation (-10 to +10 deg) and scale (0.92 to 1.08)
    angle = float(rng.uniform(-10.0, 10.0))
    scale = float(rng.uniform(0.92, 1.08))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    # Small translation (-2 to +2 pixels)
    M[0, 2] += float(rng.uniform(-2.0, 2.0))
    M[1, 2] += float(rng.uniform(-2.0, 2.0))
    aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 2. Symmetric classes (Class 3 Triangle & Class 4 Up Arrow) allow horizontal flip
    if label in (3, 4) and rng.random() < 0.35:
        aug = cv2.flip(aug, 1)

    # 3. Brightness and contrast jitter (simulating shadows / glare)
    alpha = float(rng.uniform(0.75, 1.25))  # contrast
    beta = float(rng.uniform(-25.0, 25.0))  # brightness
    aug = np.clip(aug.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Occasional slight motion/defocus blur (30% chance)
    if rng.random() < 0.30:
        aug = cv2.GaussianBlur(aug, (3, 3), sigmaX=0.8)

    return aug
