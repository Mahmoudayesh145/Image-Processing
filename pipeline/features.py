"""
Stage 8: Parallel Feature Branches
==================================
Implements 5 specialized feature extraction branches:
- Branch A: Global HOG (64x64, 9 ori, 8x8 cell, 2x2 block, L2-Hys) -> 1764 features
- Branch A2: Inner-Crop ROI HOG (central 60%, 32x32, 4x4 or 8x8 cell) -> 324 features
- Branch B: Spatial Local Binary Patterns (P=8, R=1, uniform, 4x4 grid) -> 160 features
- Branch C: Soft Color Grid (Lab a*, b*, HSV Sat downsampled to 6x6) -> 108 features
- Branch D: Fixed-Geometry Concentric Cues (inner disc, outer ring, 4 corners) -> 13 features
- Branch E: Standardized Quality Vector (Stage 2 metrics) -> 5 features
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from pipeline.quality import QualityExtractor


class FeatureBranchExtractor:
    def __init__(self, quality_thresholds_path: str = "evaluation_harness/quality_thresholds.json"):
        self.quality_extractor = QualityExtractor(quality_thresholds_path)

    def extract_branch_a(self, lum_64: np.ndarray) -> np.ndarray:
        """Branch A: Global HOG (1764 features)"""
        return hog(
            lum_64,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=False,
            feature_vector=True,
        ).astype(np.float32)

    def extract_branch_a2(self, lum_64: np.ndarray) -> np.ndarray:
        """Branch A2: Inner-ROI HOG on central 60% (324 features)"""
        # Crop central 60%
        margin = int(64 * 0.20)  # 12 px margin -> 40x40 center
        crop = lum_64[margin:64 - margin, margin:64 - margin]
        resized = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
        # HOG with 8x8 cells -> 3x3 blocks * 36 = 324 features
        return hog(
            resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=False,
            feature_vector=True,
        ).astype(np.float32)

    def extract_branch_b(self, lum_64: np.ndarray) -> np.ndarray:
        """Branch B: Spatial LBP (160 features)"""
        # P=8, R=1 uniform produces 10 output bins (0..9)
        lbp = local_binary_pattern(lum_64, P=8, R=1, method="uniform")
        hists = []
        cell_size = 16  # 4x4 grid of 16x16 cells
        for r in range(4):
            for c in range(4):
                cell = lbp[r * cell_size:(r + 1) * cell_size, c * cell_size:(c + 1) * cell_size]
                h, _ = np.histogram(cell.ravel(), bins=10, range=(0, 10))
                # L1 normalize
                s = float(np.sum(h))
                hists.append((h / max(s, 1.0)).astype(np.float32))
        return np.concatenate(hists)

    def extract_branch_c(self, img_bgr_64: np.ndarray) -> np.ndarray:
        """Branch C: Soft Color Grid (108 features: 6x6 x 3 channels)"""
        lab = cv2.cvtColor(img_bgr_64, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(img_bgr_64, cv2.COLOR_BGR2HSV)
        
        a_chan = lab[:, :, 1]
        b_chan = lab[:, :, 2]
        s_chan = hsv[:, :, 1]

        # Downsample to 6x6 with INTER_AREA (blurring spatial color layout)
        a_grid = cv2.resize(a_chan, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        b_grid = cv2.resize(b_chan, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        s_grid = cv2.resize(s_chan, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        return np.concatenate([a_grid.ravel(), b_grid.ravel(), s_grid.ravel()])

    def extract_branch_d(self, img_bgr_64: np.ndarray) -> np.ndarray:
        """Branch D: Concentric Geometric Cues (13 features)"""
        lab = cv2.cvtColor(img_bgr_64, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(img_bgr_64, cv2.COLOR_BGR2HSV).astype(np.float32)

        L = lab[:, :, 0]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        s = hsv[:, :, 1]

        # Generate radial distance map from center (31.5, 31.5)
        y, x = np.ogrid[:64, :64]
        cx, cy = 31.5, 31.5
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / 32.0  # Normalized radius 0..1 at edge

        # Zone 1: Inner disc (r < 0.55)
        m_inner = (r < 0.55)
        # Zone 2: Outer ring (0.70 < r < 0.95)
        m_ring = (r >= 0.70) & (r <= 0.95)
        # Zone 3: 4 Corners (8x8 box in each corner)
        m_corners = np.zeros((64, 64), dtype=bool)
        m_corners[:8, :8] = True
        m_corners[:8, -8:] = True
        m_corners[-8:, :8] = True
        m_corners[-8:, -8:] = True

        def zone_stats(mask):
            return [
                float(np.mean(L[mask])) / 255.0,
                float(np.mean(a[mask])) / 255.0,
                float(np.mean(b[mask])) / 255.0,
                float(np.mean(s[mask])) / 255.0,
            ]

        inner_stats = zone_stats(m_inner)
        ring_stats = zone_stats(m_ring)
        corner_stats = zone_stats(m_corners)

        # Mass ratio: corner intensity vs center intensity (identifies triangles vs circles)
        corner_mass_ratio = float(np.mean(L[m_corners]) / max(np.mean(L[m_inner]), 1.0))

        return np.array(inner_stats + ring_stats + corner_stats + [corner_mass_ratio], dtype=np.float32)

    def extract_branch_e(self, raw_quality_5: np.ndarray) -> np.ndarray:
        """Branch E: Standardized Quality Vector (5 features)"""
        return self.quality_extractor.standardize_quality(raw_quality_5)
