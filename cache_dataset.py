"""
cache_dataset.py — Model 3 Parallel Feature Caching Utility (Root Entry Point).
================================================================================
Caches canonical 6,267-D training set features in parallel.
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.cache_dataset import *
from model3.cache_dataset import load_cached_dataset, extract_and_cache_dataset

if __name__ == "__main__":
    extract_and_cache_dataset(force=False)
