"""
Unit tests for Stage 1: Load and Sanitize
"""

import tempfile
from pathlib import Path
import cv2
import numpy as np
import pytest

from pipeline.sanitize import (
    FALLBACK_CLASS,
    list_png_files,
    load_and_sanitize_image,
)


def test_stage1_loading_and_filtering():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. Valid BGR PNG
        valid_bgr = np.full((32, 32, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "01_valid.png"), valid_bgr)

        # 2. Grayscale PNG
        gray = np.full((28, 28), 200, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "02_gray.png"), gray)

        # 3. RGBA PNG
        rgba = np.full((40, 40, 4), 255, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "03_rgba.png"), rgba)

        # 4. 16-bit Grayscale PNG
        gray16 = np.full((30, 30), 32000, dtype=np.uint16)
        cv2.imwrite(str(tmp_path / "04_16bit.png"), gray16)

        # 5. Non-PNG file
        with open(tmp_path / "notes.txt", "w") as f:
            f.write("Autograder ignore this!")

        # 6. Corrupted PNG
        with open(tmp_path / "99_corrupt.png", "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\nCorruptedGarbageBytes\x00\x00\x00")

        # 7. Empty PNG
        (tmp_path / "00_empty.png").touch()

        # Check listing: only .png files, sorted
        png_list = list_png_files(tmp_path)
        png_names = [p.name for p in png_list]
        expected_names = [
            "00_empty.png",
            "01_valid.png",
            "02_gray.png",
            "03_rgba.png",
            "04_16bit.png",
            "99_corrupt.png",
        ]
        assert png_names == expected_names, f"Unexpected list: {png_names}"
        assert "notes.txt" not in png_names

        # Check valid BGR
        img1 = load_and_sanitize_image(tmp_path / "01_valid.png")
        assert img1 is not None
        assert img1.shape == (32, 32, 3)
        assert img1.dtype == np.uint8

        # Check Grayscale -> 3-channel BGR
        img2 = load_and_sanitize_image(tmp_path / "02_gray.png")
        assert img2 is not None
        assert img2.shape == (28, 28, 3)
        assert img2.dtype == np.uint8

        # Check RGBA -> 3-channel BGR
        img3 = load_and_sanitize_image(tmp_path / "03_rgba.png")
        assert img3 is not None
        assert img3.shape == (40, 40, 3)
        assert img3.dtype == np.uint8

        # Check 16-bit -> 8-bit BGR
        img4 = load_and_sanitize_image(tmp_path / "04_16bit.png")
        assert img4 is not None
        assert img4.shape == (30, 30, 3)
        assert img4.dtype == np.uint8

        # Check Corrupt file -> returns None safely
        img_bad = load_and_sanitize_image(tmp_path / "99_corrupt.png")
        assert img_bad is None

        # Check Empty file -> returns None safely
        img_empty = load_and_sanitize_image(tmp_path / "00_empty.png")
        assert img_empty is None


if __name__ == "__main__":
    test_stage1_loading_and_filtering()
    print("Stage 1 Unit Tests Passed Successfully!")
