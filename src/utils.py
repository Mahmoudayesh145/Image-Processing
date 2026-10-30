"""
src/utils.py — Dataset loading, deduplication, and perceptual hashing.
"""

import hashlib
from pathlib import Path
from typing import List, Tuple, Dict
import cv2
import numpy as np


def read_image_safe(file_path: Path) -> np.ndarray | None:
    """Safely reads an image from disk (handles non-ASCII Windows paths)."""
    try:
        data = np.fromfile(str(file_path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def compute_md5(file_path: Path) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> str:
    """
    Computes an 8x8 difference hash (dHash) so near-duplicate images
    get grouped together during Cross-Validation without collapsing classes.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return "".join(["1" if b else "0" for b in diff.flatten()])


def load_training_dataset(data_dir: str, deduplicate: bool = True) -> Tuple[List[np.ndarray], np.ndarray, List[str], List[Path]]:
    """
    Scans class directories 0..4, removes exact byte duplicates if requested,
    and returns (images, labels, group_ids, paths).
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Training directory not found: {root}")

    images: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[str] = []
    paths: List[Path] = []
    seen_md5: Dict[str, Path] = {}
    skipped_dups = 0

    class_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )

    for c_dir in class_dirs:
        label = int(c_dir.name)
        files = sorted([p for p in c_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"])
        for f_path in files:
            if deduplicate:
                md5 = compute_md5(f_path)
                if md5 in seen_md5:
                    skipped_dups += 1
                    continue
                seen_md5[md5] = f_path

            img = read_image_safe(f_path)
            if img is None:
                continue

            # Group strictly by full 64-bit perceptual dHash within each class
            group_id = f"{label}_{compute_dhash(img, hash_size=8)}"

            images.append(img)
            labels.append(label)
            groups.append(group_id)
            paths.append(f_path)

    print(f"[Dataset Loader] Loaded {len(images)} valid PNG images across {len(class_dirs)} classes "
          f"(Removed {skipped_dups} exact duplicates).")
    return images, np.array(labels, dtype=np.int64), groups, paths