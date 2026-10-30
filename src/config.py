"""
src/config.py — Centralized hyperparameters and pipeline constants.
Keeping all parameters here makes the 2-Hour Feature Extension fast and clean.
"""

RANDOM_SEED = 42

# Target canonical resolution (48x48 preserves inner '20' vs '30' digit clarity)
CANONICAL_SIZE = (48, 48)

# Inner ROI crop coordinates for 48x48 image (central 50% where digits/glyphs live)
INNER_ROI_SLICE = (slice(12, 36), slice(12, 36))  # 24x24 crop

# Preprocessing parameters
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID_SIZE = (4, 4)
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 50
BILATERAL_SIGMA_SPACE = 50
UNSHARP_AMOUNT = 0.6  # Weight for unsharp masking on blurry images
BLUR_LAPLACIAN_THRESHOLD = 80.0  # Apply stronger sharpening when variance < threshold

# Global HOG parameters (captures outer sign geometry: Circle vs Triangle)
GLOBAL_HOG_PARAMS = {
    "win_size": (48, 48),
    "block_size": (16, 16),
    "block_stride": (8, 8),
    "cell_size": (8, 8),
    "nbins": 9,
}

# Fine-grained Inner ROI HOG parameters (captures '2' vs '3', truck, cross, arrow)
INNER_HOG_PARAMS = {
    "win_size": (24, 24),
    "block_size": (8, 8),
    "block_stride": (4, 4),
    "cell_size": (4, 4),
    "nbins": 9,
}

# Color & Spatial Zoning parameters
HSV_H_BINS = 18
HSV_S_BINS = 8
HSV_V_BINS = 8
ZONING_GRID = (6, 6)  # Downsampled 6x6 inner intensity template (36 features)

# Class mapping
CLASS_NAMES = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Heavy Trucks",
    3: "Priority at Intersection",
    4: "Go Straight",
}
