# Athena — Architecture, Caching System & 2-Hour Extension Playbook

> **100% Classical Image Processing & Classical Machine Learning** (zero deep learning, zero neural networks, Python 3.13, CPU-only, offline, deterministic).  
> Main entry point: [`predict.py`](predict.py) · Training & tooling: [`src/train.py`](src/train.py) · Central knobs: [`src/config.py`](src/config.py)

---

## 1. Repository Map & Single-Responsibility Modules

```text
Image-Processing-Athena/
├── predict.py              # CLI inference entrypoint (--input-dir, --output-csv, --model-dir, --include-conf)
├── requirements.txt        # Exact minimal classical deps (numpy, opencv-python-headless, scikit-learn, scikit-image, joblib)
├── ATHENA_GUIDE.md         # This architecture + caching + 2-hour extension manual
├── models/                 # 6 modular LZMA-compressed (<99 MB each, total 245.30 MB) checkpoints
│   ├── athena_meta.joblib  # PipelineConfig, quality thresholds, PCA/LDA/scalers/centroids, expert_weights (29.72 MB)
│   ├── athena_vb.joblib    # Pillar 1: View-B SVMs & Rich HistGB (52.75 MB)
│   ├── athena_ay.joblib    # Pillar 2: 17-group Unified SVM, Hellinger-LR & Tree Ensemble (45.79 MB)
│   ├── athena_vc.joblib    # Pillar 3: View-C Inner-Norm SVM, ExtraTrees & HistGB (17.89 MB)
│   ├── athena_pg.joblib    # Pillar 4: Retinex/Chroma/Gabor/Polar-DT/ULBP/Ring-Aligned 6 experts (31.75 MB)
│   └── athena_spec.joblib  # Stage-2 binary specialists Spec01 (0v1), Spec12 (1v2), Spec42 (4v2), SpecExtra (67.39 MB)
└── src/
    ├── config.py           # PipelineConfig dataclass (all hyperparameters, TTA, and extension hooks)
    ├── sanitize.py         # Safe I/O, extension/recursive filtering, and classical HSV ROI localizer
    ├── quality.py          # Light/dark/blur/contrast quality telemetry (`compute_raw_quality`, `calibrate_quality_thresholds`)
    ├── preprocess.py       # Scanline & S&P repair, Telea foliage/occlusion cleanup, 4 views (A, B, C, P4), TTA & prefilters
    ├── features.py         # All hand-crafted feature groups (HOG, Color Hist/Ratios, Shape, Gabor, Polar-DT, ULBP, Ring)
    ├── augment.py          # Dual-regime (Mild + 16-Stress) + Targeted Bokeh/Dark/Haze pools + dynamic rare-class balancing
    ├── ensemble.py         # 4 Pillars + Stage-2 Cascade + TTA gating + float16 SVM LZMA packing/dequantization
    └── train.py            # Hash-verified caching, `--reuse-cache`, `--profile fast/full`, `--sync-meta`, `--eval-dir`, CV
```

---

## 2. Verified Athena Benchmark Results (`predict.py` CLI)

All numbers below were measured via the clean CLI entrypoint [`predict.py`](predict.py) after final scalar calibration (`sp12_beta=0.07`, `sp42_beta=0.35`, `tta_weights=(0.44, 0.16, 0.14, 0.13, 0.13)`, and tuned `DEFAULT_EXPERT_WEIGHTS`).

### A. External Hard & Stress Archives (`4,650` Images)

| Dataset | Model | Accuracy (Correct/N) | Weighted F1 | Macro F1 | C0 | C1 | C2 | C3 | C4 | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gtsrb_test_hard`** (2,250) | **`Athena`** | **95.24%** (`2,143/2,250`) | **95.24%** | **92.64%** | **80.3** | **96.0** | **94.7** | **96.8** | **95.5** | 355.5s |
| | `Peregrine` | 95.24% (`2,143/2,250`) | 95.24% | 92.52% | 79.7 | 95.9 | 94.8 | 96.9 | 95.3 | cached |
| | `Mockingbird` | 94.36% (`2,123/2,250`) | 94.36% | 91.56% | 78.3 | 95.0 | 94.0 | 95.8 | 94.6 | cached |
| | `ayesh_dec` (Ayesh v4) | 94.04% (`2,116/2,250`) | 94.11% | 89.89% | 70.2 | 94.9 | 94.4 | 95.1 | 94.9 | cached |
| | `lickmyheel` | 93.64% (`2,107/2,250`) | 93.67% | 90.24% | 74.2 | 94.8 | 93.1 | 94.8 | 94.3 | cached |
| | `super_fusion` | 93.11% (`2,095/2,250`) | 93.08% | 89.39% | 71.9 | 93.8 | 92.9 | 94.5 | 93.9 | cached |
| | `ayesh_new` (Team 7 Phase 0) | 91.02% (`2,048/2,250`) | 91.07% | 86.39% | 64.6 | 92.1 | 91.0 | 92.6 | 91.7 | cached |
| **`eda.zip`** (500) | **`Athena`** | **96.20%** (`481/500`) | **96.19%** | **96.19%** | **91.8** | **91.7** | **98.0** | **100.0** | **99.5** | 107.6s |
| | `Peregrine` | 96.00% (`480/500`) | 95.99% | 95.99% | 91.2 | 91.3 | 98.0 | 100.0 | 99.5 | cached |
| | `Mockingbird` | 95.40% (`477/500`) | 95.40% | 95.40% | 90.2 | 90.8 | 97.5 | 99.5 | 99.0 | cached |
| | `ayesh_new` (Team 7 Phase 0) | 94.40% (`472/500`) | 94.38% | 94.38% | 89.3 | 89.0 | 96.6 | 98.5 | 98.5 | cached |
| **`hard.zip`** (500) | **`Athena`** | **91.20%** (`456/500`) | **91.15%** | **91.15%** | **83.7** | **82.7** | **93.4** | **99.5** | **96.4** | 146.9s |
| | `Peregrine` | 91.00% (`455/500`) | 90.96% | 90.96% | 83.7 | 82.7 | 93.0 | 99.0 | 96.4 | cached |
| | `Mockingbird` | 90.40% (`452/500`) | 90.30% | 90.30% | 84.3 | 81.7 | 91.1 | 99.5 | 94.9 | cached |
| | `ayesh_new` (Team 7 Phase 0) | 85.20% (`426/500`) | 84.91% | 84.91% | 73.0 | 72.9 | 88.1 | 98.0 | 92.5 | cached |
| **`images.zip`** (1,400) | **`Athena`** | **85.64%** (`1,199/1,400`) | 85.53% | **85.17%** | 80.2 | 76.4 | 71.8 | **99.8** | **97.6** | 373.1s |
| | `Peregrine` | 85.14% (`1,192/1,400`) | 85.02% | 84.67% | 79.9 | 75.9 | 70.5 | 99.5 | 97.6 | cached |
| | `Mockingbird` | 85.64% (`1,199/1,400`) | 85.61% | 85.17% | 79.0 | 77.3 | 73.3 | 99.5 | 96.8 | cached |
| | `lickmyheel` | **86.43%** (`1,210/1,400`) | **86.53%** | **86.19%** | 81.4 | 75.8 | 78.0 | 99.5 | 96.2 | cached |
| | `ayesh_new` (Team 7 Phase 0) | 81.21% (`1,137/1,400`) | 81.11% | 80.49% | 71.9 | 71.2 | 65.5 | 98.8 | 95.1 | cached |

<details>
<summary>Athena Confusion Matrices on External Archives</summary>

- **`gtsrb_test_hard` (`2,143/2,250`, errors: `4->2: 25`, `1->2: 24`, `2->3: 16`, `0->1: 11`, `1->0: 10`, `1->3: 5`, `4->3: 4`, `4->1: 3`):**
  ```text
  [[ 47  11   2   0   0]
   [ 10 680  24   5   1]
   [  0   2 641  16   1]
   [  0   1   2 417   0]
   [  0   3  25   4 358]]
  ```
- **`eda.zip` (`481/500`):** `[[89, 10, 0, 0, 1], [4, 94, 2, 0, 0], [1, 1, 98, 0, 0], [0, 0, 0, 100, 0], [0, 0, 0, 0, 100]]`
- **`hard.zip` (`456/500`):** `[[85, 12, 2, 1, 0], [17, 79, 4, 0, 0], [1, 0, 99, 0, 0], [0, 0, 0, 100, 0], [0, 0, 7, 0, 93]]`
- **`images.zip` (`1,199/1,400`):** `[[174, 22, 2, 1, 1], [34, 256, 10, 0, 0], [26, 92, 182, 0, 0], [0, 0, 0, 300, 0], [0, 0, 13, 0, 287]]`

</details>

### B. `test_data/` All 9 Suites Benchmark (`3,025` Images)

| Suite (`test_data/`) | `AyDec` | `Mock` | `Pere` | **`Athena` Acc** | **`Athena` WF1** | Correct / N | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kaggle GTSRB Held-Out (`2,250`) | **99.96%** | 99.91% | 99.91% | **99.91%** | **99.91%** | 2,248 / 2,250 | 182.3s |
| Verified Real-World (`150`) | 93.33% | 93.33% | 94.00% | **94.00%** | **93.78%** | 141 / 150 | 32.6s |
| Legacy Real-World (`100`) | 83.00% | 83.00% | 84.00% | **84.00%** | **83.49%** | 84 / 100 | 27.7s |
| Tree Foliage & Branches (`100`) | 96.00% | 97.00% | 97.00% | **97.00%** | **96.94%** | 97 / 100 | 21.0s |
| Buildings, Walls & Poles (`100`) | **98.00%** | 97.00% | 97.00% | **97.00%** | **96.97%** | 97 / 100 | 19.6s |
| Graffiti & Stickers (`100`) | **98.00%** | **98.00%** | **98.00%** | **98.00%** | **97.97%** | 98 / 100 | 19.6s |
| Rain/Fog/Night/Glare/Noise (`100`) | **99.00%** | 97.00% | 98.00% | **98.00%** | **97.97%** | 98 / 100 | 20.6s |
| Tilt, Blur & Low-Res (`100`) | **96.00%** | 92.00% | 93.00% | **94.00%** | **93.98%** | 94 / 100 | 23.9s |
| Extreme Occluded Grid (`25`) | 92.00% | **96.00%** | **96.00%** | **96.00%** | **95.96%** | 24 / 25 | 14.4s |
| **Verified+Stress Combined (`675`)** | — | — | 96.00% / 95.95% | **96.15%** | **96.10%** | **649 / 675** | — |
| **Unweighted Mean (All 9 Suites)** | 95.03% | 94.80% | 95.21% | **95.32%** | — | — | — |

### C. `images.zip` Per-Condition Breakdown (`20` Stress Regimes, `N=1,400`)

| Condition | `ay_dec` | `mock` | `pere` | **`Athena`** | Condition | `ay_dec` | `mock` | `pere` | **`Athena`** |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `compound_foliage_plus_blur` | 60.00% | 70.00% | 70.00% | **70.00%** | `heavy_snow_slush_splatter` | 80.00% | 84.00% | 80.00% | **80.00%** |
| `corrupted_sensor_dropout` | 88.00% | 92.00% | 92.00% | **92.00%** | `mud_grime_spray` | 86.00% | 94.00% | 94.00% | **94.00%** |
| `dense_tree_foliage` | 78.89% | 81.11% | 84.44% | **86.67%** | `night_headlight_glare` | 76.00% | 72.00% | 74.00% | **74.00%** |
| `diagonal_barrier_slash` | 76.00% | 80.00% | 80.00% | **80.00%** | `occl_bottom_half` | 74.44% | 82.22% | 75.56% | **77.78%** |
| `eda_dusk_shadow` | 91.11% | **100.00%** | **100.00%** | **100.00%** | `occl_center_box` | 67.78% | 71.11% | **73.33%** | **73.33%** |
| `eda_motion_blur_noise` | 77.78% | 77.78% | 83.33% | **84.44%** | `occl_left_half` | 86.67% | 90.00% | **92.22%** | **90.00%** |
| `eda_sun_glare` | 86.67% | 91.11% | 91.11% | **91.11%** | `occl_right_half` | **84.44%** | 80.00% | 80.00% | **80.00%** |
| `extreme_backlight_silhouette` | 92.00% | **100.00%** | 98.00% | **100.00%** | `occl_top_half` | 84.44% | **97.78%** | 91.11% | **93.33%** |
| `extreme_distance_pixelation` | 86.00% | **94.00%** | 90.00% | **92.00%** | `quadrant_dual_cutout` | **84.00%** | **84.00%** | **84.00%** | **84.00%** |
| `graffiti_spray_and_stickers` | 74.44% | **82.22%** | 80.00% | **80.00%** | `severe_perspective_warp` | 76.00% | **92.00%** | 90.00% | **90.00%** |

### D. Environment, Extension & Speed Verification Summary
- **Fresh Python 3.13 `venv` & Determinism:** Passed `pip install -r requirements.txt`, AST zero-NN check across all 10 Python files, 6/6 LZMA checks (<99 MB each, **245.30 MB** total), isolated malformed/non-PNG CLI edge cases, and two-run byte-identical CSV output.
- **Live 6-Class Incremental Extension (`--profile fast --reuse-cache`):** 5-class baseline (`N=185`) built in **87.1s** (`82.99 MB`, `100.00%` LZMA parity); adding Class 5 reused `185/217` clean rows, hit **127/128 (`99.2%`)** Class-5 accuracy across 16 stress regimes, and `predict.py` scored **15/15** held-out images across classes `0..5`.
- **Fast Inference (`tta_enabled=False`):** **1.44s** for 15 images (`~0.10s/img`); `--sync-meta` rewrites `athena_meta.joblib` in ~2s; `--eval-dir` reproduced exact **94.00% Acc / 93.78% WF1** on `real_world_verified`.

---

## 3. How the Model Works (Defense & Technical Summary)

### A. Preprocessing & Four Orthogonal Views ([`src/preprocess.py`](src/preprocess.py), [`src/sanitize.py`](src/sanitize.py))
Every image passes sequentially through:
1. **Safe ingestion (`load_and_sanitize_image`)**: decodes via `np.fromfile` + `cv2.imdecode` cleanly across 8-bit, 16-bit grayscale, RGB, and RGBA without crashing on empty/corrupted files.
2. **Artifact cleanup (`clean_sensor_artifacts`)**:
   - Optional scene localization (`enable_roi_crop`, `localize_sign_roi`): HSV red+blue morphological contour cropping for wide uncropped frames.
   - Optional pre-filter hook (`custom_prefilter` via `PREFILTER_HOOKS`).
   - Conditional periodic dark scanline interpolation (`repair_scanlines`) and conditional salt-and-pepper suppression (`repair_impulse_noise`).
3. **Four complementary classical views** (exact parity between training and `predict.py`):
   - **View B (`prepare_view_b`)**: Surgical HSV green/magenta Telea inpainting (`strict_clean_occlusions`) + neutral gray-world white balance + `[2%, 98%]` contrast stretch + quality-gated gamma correction (`gamma_target=0.47`) + high-pass local-normalized `loc_norm_32` and tight `39x39` / `60x60` crops.
   - **View A (`prepare_view_a`)**: Central-ROI sensitive foliage/graffiti Telea (`sensitive_clean_occlusions`, catches blurred foliage `S >= 42`) + dark V-lift + noise-gated bilateral/unsharp buffers (`96->48` and `96->32`).
   - **View C (`prepare_view_c`)**: `48x48` damped gray-world + Lab CLAHE + adaptive unsharp masking specifically focused on inner digit/symbol `24x24` `NORM_MINMAX` texture.
   - **View P4 (`prepare_view_p4`)**: Multi-scale Retinex (`msr_u8`, illumination invariance against shadows & glare) + CLAHE YCrCb local z-score (`zloc_u8`) alongside BGR `64x64`.

### B. Feature Families & Dimensionality Reduction ([`src/features.py`](src/features.py))
- **Edge & gradient structure**: Multi-scale HOG (`48x48`, `32x32`, `24x24`, adaptive `loc_norm_32`, radial/ring-aligned `F7_ring`), Sobel edge orientations, inner radial/profile cuts (`B_in12_prof`, `B_Mce`, `B_Mdt`).
- **Color & anti-glare invariance**: Lab/HSV histograms & ratios, chroma/opponent normalized ratios (`F2_chroma`), HSV boundary cues (`C_col`, `C_sem`).
- **Texture, frequency & geometry**: Gabor filter bank (`F3_gabor`), log-polar & distance transform (`F4_pol_dt`), uniform local binary patterns (`F5_ulbp`), geometric contour cues, plus `CUSTOM_FEATURE_HOOKS`.
- **Subspace transforms**: Group `sqrt(D)` scaling + smooth `tanh` soft-clipping (`transform_group_scaled`), signed power-`0.5` **Hellinger kernel maps** (`hellinger_power_map`) + L2 row normalization, PCA, regularized shrinkage LDA, and class-prototype cosine margins.

### C. Two-Stage Ensemble Architecture & Quantization ([`src/ensemble.py`](src/ensemble.py))
- **Stage 1 — 15 Diverse Primary Experts across 4 Pillars** (`DEFAULT_EXPERT_WEIGHTS`, tuned convex weights summing to `1.0`):
  - *Pillar 1 (View B)*: `vb_svm_raw_nat`, `vb_svm_hl_bal`, `vb_hgb_rich` (weight `0.116`)
  - *Pillar 2 (Unified 17-Group)*: `ay_stress_rbf`, `ay_hl_lr`, `ay_tree` (HGB+ET blend) (weight `0.208`)
  - *Pillar 3 (View C Inner-Norm)*: `hm_svm_rbf_bal`, `hm_extra_trees`, `hm_hgb` (weight `0.269`)
  - *Pillar 4 (Peregrine/Athena Retinex+Chroma+Gabor+Polar+ULBP+Ring)*: `pg_comb_hl_lr`, `pg_comb_cal_lsvc`, `pg_rcr_hl_lr`, `pg_super_rbf`, `pg_super_et`, `pg_super_hgb` (weight `0.407`)
- **Stage 2 — Gated Pairwise Binary Specialists** (`_apply_pairwise_specialist`):
  - **Spec42 (`sp42_beta=0.35`, margin `< 0.40`)**: Class 4 (Go Straight) vs Class 2 (No Passing) anti-glare/bokeh specialist.
  - **Spec12 (`sp12_beta=0.07`, margin `< 0.25`)**: Class 1 (Speed 30) vs Class 2 (No Passing) inner-Lab chromaticity specialist (kept conservative so global domain shifts like heavy color casts cannot destabilize Stage 1).
  - **Spec01 (`sp01_alpha=0.75`, `sp01_thresh=0.46`, `sp01_trig_p0=0.28`)**: Class 0 (Speed 20) vs Class 1 (Speed 30) equalized digit specialist handling minor class-0 scarcity.
  - **SpecExtra**: Arbitrary additional `(neg_cls, pos_cls, gate_margin, beta)` binary specialists via `extra_pair_specialists`.
- **Confidence-Gated Border-Replicate TTA (`generate_tta_views`, `predict_proba_batch`)**:
  - Runs 4 shifted `(-2/+2 px)` border-replicated views ONLY when `max_p < 0.85` or pairwise margins fall inside `tta_trigger_pairs`, blending component probabilities with `tta_weights = (0.44, 0.16, 0.14, 0.13, 0.13)`.
- **LZMA Storage Optimization (`save_lzma_bundle`, `load_models`)**:
  - Packs SVM `support_vectors_` and `_dual_coef_` to `float16` inside `("lzma", 6)` archives (every file `< 99 MB`, restores `float64` cleanly on load, verified `100.00%` prediction parity).

---

## 4. How the Caching System Works (Why Iteration Is Fast)

Training data augmentation + multi-view extraction takes ~55 min from scratch on 6,960 images, while classifier fitting in `full` RBF-SVC mode takes ~57 min. **Athena breaks this bottleneck with a 3-tier hash-verified cache system in [`src/train.py`](src/train.py):**

```mermaid
flowchart LR
    C["PipelineConfig + Source Files"] --> H1["compute_raw_extract_hash(): preprocess/features/ROI/prefilter/custom_keys"]
    C --> H2["compute_aug_hash(): augment counts + augment.py"]
    C --> H3["compute_pipeline_hash(): H1 + H2 (ignores profile, SVM C, betas, TTA)"]
    H3 -->|"Exact match & N unchanged"| F["100% Cache Hit (~1s load)"]
    H1 -->|"--reuse-cache + H1 matches"| R["Incremental Cache: Copy unchanged rows in RAM + extract ONLY delta images (~15s)"]
    H3 -->|"Code/feature change"| B["Full Re-Extract (~55m) -> Save {raw_hash, aug_hash, spread_thresh, signatures}"]
```

1. **Invariant Pipeline Hash (`compute_pipeline_hash`)**:
   - Deliberately **excludes** estimator/routing knobs (`_ROUTING_AND_MODEL_ONLY_FIELDS`: `train_profile`, `nystroem_components`, `vb_svm_c`, `sp*_beta`, `tta_*`, `unknown_conf_thresh`, `extra_pair_specialists`, `active_pillars`, etc.).
   - Switching between `--profile full` and `--profile fast`, adding binary specialists, or tuning hyperparameters **automatically reuses the full feature cache**.
2. **Signature-Indexed Incremental Reuse (`--reuse-cache`)**:
   - Every cache stores `"raw_hash"`, `"aug_hash"`, `"spread_thresh"`, `"rare_classes"`, and `"signatures"` (`(label, file_name, H, W)` per training image).
   - When new training images/classes are added and `--reuse-cache <prev_cache.joblib>` is passed:
     - Matches unchanged images by signature, copies `br_clean` rows straight from RAM, and extracts clean features **only for new indices (`delta_idx`)**.
     - Preserves the previous calibrated `spread_thresh` so View-B normalization stays consistent between old and new images without re-extracting 6,960 images.
     - Remaps parent indices in mild (`br_m`), stress (`br_s`), and targeted bokeh/dark (`br_t`) pools and generates augmentations **only for new images** (so long as `aug_hash` and prior-class rarity haven't shifted).
3. **Config-Only Instant Model Update (`--sync-meta`)**:
   - Changing any inference setting (`unknown_conf_thresh`, `tta_enabled`, `sp*_beta`, `allowed_extensions`, `recursive_input_scan`, `active_pillars`, `class_prior_multipliers`, `DEFAULT_EXPERT_WEIGHTS`) needs **zero retraining** — run `--sync-meta` to rewrite `athena_meta.joblib` in **~2 seconds**.
4. **`--profile fast` Classifier Substitution**:
   - In `full` mode: exact `SVC(rbf)` + shrinkage `LDA` + `HistGradientBoostingClassifier`.
   - In `--profile fast` mode: replaces the slow single-threaded `O(n^2)/O(D^3)` bottlenecks with mathematically matched `Nystroem(gamma=1/(D*var(X))) + LogisticRegression`, `PCA(220) + LDA`, and 6-core `RandomForestClassifier` (~100x faster fit, e.g. **87s total** on 185 images, **~1–4 min** on full data with cache reuse).

---

## 5. Dec 12 Two-Hour Extension Playbook (< 5 Min Action Recipes)

### Step 0 (Minute 0–5): Baseline Check Before Touching Code
Inspect the new task document and evaluate your current weights against any sample/val folder first:
```bash
python -m src.train --eval-dir "<new_val_dir>"
# Add --labels-csv <file> if validation is a flat folder + CSV
```
Record Accuracy, Weighted F1, Confusion Matrix, and Confidence quantiles `[min, p5, p10, p25, p50]`.

---

### Recipe 1: Adding New Sign Class(es) (`5, 6, ...`)
1. Place new class folders (`Training Set/5/`, `Training Set/6/`, ...) or build a `file_name,class` CSV.
2. In [`src/config.py`](src/config.py):
   - Add any **non-horizontally-symmetric** new class (e.g. Left/Right turn arrow) to `symmetric_classes = (3, 4, 5)` so mild flip aug doesn't mirror labels.
   - If a new pair `(a, b)` confuses in confusion matrix, add `(neg_cls, pos_cls, gate_margin, beta)` to `extra_pair_specialists`, e.g. `extra_pair_specialists = ((0, 5, 0.35, 0.30),)`.
3. Train incrementally in fast mode (~1–4 min):
   ```bash
   python -m src.train --data-dir "<data_dir>" --cache-dir "<cache>" \
     --reuse-cache "<prev_full_cache.joblib>" --profile fast --train-final
   ```
   *(If validation uses flat folder + CSV, pass `--labels-csv "<labels.csv>"`.)*

### Recipe 2: Rejecting "Unknown / No-Sign / Out-of-Distribution" Images (`-1`)
- **Zero-retrain thresholding (2 seconds):**
  1. Run `python -m src.train --eval-dir "<known_val>"` and check `p5/p10` confidence quantiles vs confidence on unknown/background images.
  2. Set `unknown_conf_thresh = 0.62` (and target `unknown_label = -1` or `5`) in [`src/config.py`](src/config.py).
  3. Run `python -m src.train --sync-meta`. *(No SVM/Tree retraining needed!)*
- **If training samples for the background class are provided:** Treat it as class `5` using **Recipe 1** AND tune `unknown_conf_thresh` / `class_prior_multipliers`.

### Recipe 3: Uncropped Street Scenes / Large Background Frames (ROI Localization)
1. Test on sample wide images first; check bounding box size vs frame size.
2. In [`src/config.py`](src/config.py), enable classical HSV red/blue morphological localization:
   ```python
   enable_roi_crop: bool = True
   roi_min_side: int = 88      # leave already-cropped <=88px tiles untouched
   roi_pad_ratio: float = 0.14
   ```
3. Notice `enable_roi_crop` automatically updates `raw_hash` (so caches never mix uncropped & cropped features). Retrain quickly with `--profile fast --train-final`, or test `localize_sign_roi` in [`src/sanitize.py`](src/sanitize.py) first if the new signs aren't red/blue (e.g. yellow diamond — add yellow HSV range `(18, 80, 70)..(35, 255, 255)` inside `localize_sign_roi`!).

### Recipe 4: New Image Corruptions / Defects (Salt-and-Pepper, Rain, Night, Rotation, Fog)
- **Inference-side filter:** Set `custom_prefilter = "median3"` or `"bilateral"` in [`src/config.py`](src/config.py) — OR register a new OpenCV filter via `@register_prefilter("my_filter")` in [`src/preprocess.py`](src/preprocess.py) (automatically runs inside `clean_sensor_artifacts` during BOTH training and inference!).
- **Extreme 90°/180° rotation or mirror requirement:** Edit `generate_tta_views` in [`src/preprocess.py`](src/preprocess.py) or `apply_mild_variation` in [`src/augment.py`](src/augment.py).
- **Training-side stress simulation:** Register `@register_stress_mode("my_defect")` inside [`src/augment.py`](src/augment.py) and retrain with `--profile fast --train-final`.

### Recipe 5: Adding a Domain-Specific Visual Descriptor (Shape, Symbol, Template, Color)
1. Register a pure classical feature function in [`src/features.py`](src/features.py):
   ```python
   @register_custom_feature("X_custom")
   def extract_x_custom(img_bgr: np.ndarray, views: dict) -> np.ndarray:
       # Access img_bgr, views["vb"], views["va"], views["vc"], views["vp4"]
       return vec.astype(np.float32)
   ```
2. Add `"X_custom"` to `custom_feature_keys = ("X_custom",)` in [`src/config.py`](src/config.py).
3. It is automatically standardized, Hellinger-mapped, and fed into Pillar-4 linear, RBF/Nystroem, and Tree experts (`--profile fast --train-final`).

### Recipe 6: File Format, Nested Subfolders, or CSV Format Changes
- **New extensions (`.jpg`, `.bmp`, etc.):** Update `allowed_extensions = (".png", ".jpg", ".jpeg")` in [`src/config.py`](src/config.py) + `python -m src.train --sync-meta` (**2s**, zero retrain!).
- **Subfolders in test input:** Set `recursive_input_scan = True` + `--sync-meta` (**2s**; outputs relative POSIX paths unless kept flat in [`predict.py`](predict.py)).
- **Changed CLI CSV column names / confidence column:** Update the 3 CSV lines inside [`predict.py`](predict.py) (`main`).

### Recipe 7: Strict Latency or Model Size Budget
- **3.5x faster inference (0 retrain, 2s):** Set `tta_enabled = False` in [`src/config.py`](src/config.py) and run `python -m src.train --sync-meta`.
- **Up to 6x smaller & faster (keep only best pillars):** Set `active_pillars = ("pg",)` or `("ay", "pg")` in [`src/config.py`](src/config.py) + `--sync-meta` (and remove unused `.joblib` files ONLY if shrinking repo footprint after removing their load calls in `load_models`).

### Final 3-Minute Pre-Push Checklist (Never Skip!)
```bash
# 1. Remove any temporary cache/pycache outside gitignore
find . -name "__pycache__" -delete

# 2. Run isolated determinism + non-PNG + edge-case CLI test
python predict.py --input-dir <sample_dir> --output-csv /tmp/p1.csv
python predict.py --input-dir <sample_dir> --output-csv /tmp/p2.csv
diff /tmp/p1.csv /tmp/p2.csv

# 3. Verify every model < 99 MB and CSV contract matches brief
ls -lh models/
head -n 5 /tmp/p1.csv

# 4. Commit and push cleanly
git add -A && git commit -m "Phase 2 extension: <summary>" && git push origin Athena
```
