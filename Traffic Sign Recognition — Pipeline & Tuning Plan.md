# Traffic Sign Recognition — Pipeline & Tuning Plan

Oct 27, 2026 · @Muhammad Khaled

## How this plan works

Every number in the pipeline is chosen by a repeatable experiment, never by taste, and every stage has a start value, a search range and a rule for deciding.

Five rules run through the whole plan:

1. **Freeze the evaluation first** (Step 0): the same grouped folds, the same metric, and a locked test set.
2. **Change one stage at a time**, in pipeline order, with everything downstream held at the baseline.
3. **Keep a component only if** it beats the baseline by more than fold-to-fold noise and does not hurt any defect type. Ties go to the simpler option.
4. **Pick values from the middle of a flat region**, not from a sharp peak. A peak is usually luck on this data; a plateau survives the hidden test set.
5. **Write the reason beside each value** the moment you pick it. That text is your report and your defense.

### The pipeline at a glance

&#91;embedded content: pipeline · 12 stages, 5 parallel feature branches\]

Stages 1 to 7 clean and normalize the image, stage 8 extracts five feature groups side by side, and stages 9 to 12 turn them into a label. Stage 11 is dashed because it is built only if the confusion matrix demands it. The list below gives the reason for each stage.

1. **Load and sanitize.** A crash or a malformed CSV scores zero, so this stage is about never failing.
2. **Measure quality on raw pixels.** Brightness, saturation, contrast spread, sharpness and size gate later steps and feed the classifier.
3. **Resize to a fixed S×S.** HOG and LBP need a fixed-length input.
4. **Denoise.** Every contrast boost after this multiplies noise.
5. **Illumination and contrast, on luminance only.** Flat-field, percentile stretch, adaptive gamma and CLAHE, each gated by the quality numbers.
6. **Color handling.** Fix color casts without bleaching the blue or red signs.
7. **Occlusion handling.** Robust features and training, not pixel-threshold inpainting.
8. **Feature branches.** HOG, LBP, soft color grid, fixed-geometry cues, quality vector, plus a 20-vs-30 specialist.
9. **Assemble and scale.** Group weights so no branch dominates; optional PCA.
10. **Classifier.** RBF-SVM first; an ensemble only if it earns its place.
11. **Cascade.** A dedicated 20-vs-30 classifier, if the confusion matrix says it is needed.
12. **Output.** Exact CSV, per-image fallbacks, optional test-time averaging.

## Step 0: audit the data and freeze the evaluation

Before any pipeline code, spend two days on this step; every later parameter decision is only as trustworthy as this harness.

### Data audit (answer these from the full dataset)

- Images per class and in total. This decides how many experiments we can afford and whether `class_weight` matters.
- Native size distribution (min, median, max, aspect ratio). It sets the resize size S in stage 3.
- How the degraded versions are organized, and whether a base-image or track id exists. This sets the grouping key.
- Histograms of the stage 2 quality numbers per class. They show which defects exist and how common each is.
- Whether signs are centered and tightly cropped. The center-crop and fixed-geometry features assume so.

### What gets frozen

| Item | Setting | Why |
| --- | --- | --- |
| Groups | One id per base sign; every degraded copy shares it. If no key exists, cluster near-duplicates (8×8 locally normalized thumbnails, connect pairs above a correlation threshold) and check 20 clusters by eye | Stops a clean image in train and its blurred copy in validation from inflating scores |
| Locked test set | 15% of groups, stratified by class, chosen once with seed 42, written to disk | The only unbiased final number; touched once, at the end |
| Folds | `StratifiedGroupKFold`, 5 folds on the remaining 85%, fold id saved per file | Every experiment sees identical splits, so differences are real |
| Selection metric | Weighted F1 (`f1_score(average='weighted')`) | Matches the autograder |
| Also report | Macro F1, per-class precision, recall and F1, confusion matrix, F1 per defect type | Weighted F1 hides a weak small class; per-defect F1 shows trade-offs |
| Defect labels | Rules on quality numbers or filenames: dark, washed-out, overexposed, blurred, noisy, occluded, color-cast | Needed for the per-defect guard in the tuning protocol |
| Log | One row per experiment in `results.csv`: config JSON, git commit, mean and std of weighted F1, per-class and per-defect F1, runtime | Gives the report its tables and lets us resume after a bad idea |

### Baseline B0 and the noise floor

**B0** is the simplest pipeline that works end to end: resize to 48×48, gray, percentile stretch, HOG, RBF-SVM. Every later change is compared to B0, and B0 also becomes the first working `predict.py`.

Run B0 on three different fold seeds. The spread of its weighted F1 across seeds is the **noise floor**: an improvement smaller than that is not an improvement.

## How we choose parameter values

We tune stage by stage in pipeline order with a fixed, fast proxy model, then tune the classifier last, then run one short joint pass. This keeps every comparison fair and every choice explainable.

### The loop for every stage

1. Hold everything else at its current best (initially B0).
2. Run the stage's candidate values on the frozen folds, using the proxy model: HOG with default settings plus `SVC(kernel='rbf', C=10, gamma='scale')`. It is quick and stable, so differences come from the stage and not from classifier luck.
3. Apply the selection rules below.
4. Write the chosen value, its reason and the sensitivity plot into the log.
5. Freeze the stage and move on. After the classifier is tuned, do one second pass over the three most sensitive parameters to catch interactions.

### Search design by kind of parameter

| Kind | Design | Example |
| --- | --- | --- |
| On or off | Paired A/B on identical folds | Denoise yes or no; CLAHE yes or no |
| One or two small numeric parameters | Full grid, 9 to 15 runs | CLAHE `clipLimit` {1.5, 2, 3} × tiles {2, 3, 4} |
| Scale-like classifier parameters | Log-spaced grid, coarse then fine | C {1, 3, 10, 30, 100}; gamma = `scale` × {0.25, 0.5, 1, 2, 4}; then ±1 step |
| Many interacting parameters | Random search, 30 to 60 trials, log-uniform ranges | Group weights, augmentation magnitudes |
| Values that depend on the image | A formula, not a tuned constant | Gamma from the image's own mean brightness |
| Thresholds that gate a step | Quantiles of the training set, not eyeballed numbers | "Low contrast" = bottom 40% of spread |

### Selection rules (apply in this order)

1. **Rank by mean weighted F1** across the 5 folds.
2. **Paired check.** The mean per-fold gain over the current best must exceed the noise floor, and at least 4 of 5 folds must improve. Otherwise the change is not kept.
3. **One-standard-error rule.** Among settings within one standard error of the best, choose the simplest, cheapest or most conservative.
4. **Plateau check.** The neighbors one grid step either side should score within 0.5 percentage points. If not, move to the neighbor that sits on a plateau.
5. **Per-defect guard.** Reject any change that lowers F1 on a defect type (or on class 4, the blue sign) by more than 2 points, even when the overall score rises.

The 0.5-point plateau and 2-point guard are starting heuristics; adjust them once the noise floor is measured.

### Guarding against fooling ourselves

- **Trial budget.** The more settings we compare, the more optimistic cross-validation becomes. Aim for roughly 15 configurations per stage and about 100 in total before the final check.
- **Locked test set.** It is evaluated once, with the frozen configuration. If it disappoints, we report it honestly and do not retune on it.
- **Final model.** After the locked-test check, retrain on all labeled data with the frozen configuration for the submission.
- **Sensitivity plots.** For each key parameter, plot weighted F1 against its value around the chosen setting. They justify the choice in the report and answer "why this number?" in the discussion.

### Making experiments fast

- Cache each stage's output on disk, keyed by a hash of the configuration of that stage and every stage before it. Changing a feature parameter then never re-runs preprocessing.
- Use `n_jobs` for folds and feature extraction; target under 2 minutes per experiment so hundreds of runs are possible.
- Fix every random seed (`random_state=42`, NumPy seed) so any result can be reproduced exactly.

## Stages 1 to 4: get a clean, comparable input

These stages never fail, measure the damage before touching it, give every image the same shape, and remove noise before anything amplifies it.

### Stage 1: load and sanitize

**What.** List only files whose names end in `.png`, sorted. Read each with OpenCV, convert to 3-channel uint8 BGR (handle grayscale, RGBA and 16-bit files), and wrap every image in `try/except`. If an image fails to load, still write its CSV row using the most frequent training class.

**Why.** The brief scores zero for a crash or a bad CSV, and the hidden folder may contain non-image files.

**Parameters.** None. Fixed rules, plus a unit test on a folder containing a `.txt` file, a grayscale PNG, an RGBA PNG and a corrupted PNG.

### Stage 2: measure quality on the raw pixels

**What.** Compute five numbers per image, before any resize or enhancement: mean V and mean S (HSV, 0 to 255), contrast spread (95th minus 5th percentile of gray), log of Laplacian variance of gray (sharpness), and log of the smaller native side (size).

**Why.** In the ten samples you sent, these numbers separate the defects: washed-out images have saturation of 7 to 30 and a spread of 78 to 121 gray levels (the clean sample has 179), the dark one has mean V near 63, blurred ones have low Laplacian variance. Later steps change these numbers, so they are measured first. They gate stage 5 and go to the classifier as features. Laplacian variance depends on image size, which is why size is included.

**Parameters.** The percentiles (5, 95) are fixed. Gating thresholds are not set here; stage 5 derives them from training-set quantiles.

**How to decide.** Plot the histograms per class on the full data and confirm the defect clusters exist. If they do not, the gating idea is dropped and the numbers stay as plain features.

### Stage 3: resize to a fixed S×S

**What.** Resize every image to S×S. Use `INTER_AREA` when shrinking and `INTER_LINEAR` when enlarging (cubic can ring around edges on tiny low-contrast images and invent false gradients).

**Why.** HOG and LBP vectors must have a fixed length. The sample images are 30 to 76 pixels and nearly square, so stretching is acceptable.

| Parameter | Start | Search | Decide by |
| --- | --- | --- | --- |
| S | 48 | 32, 40, 48, 64 | Median native size from the audit first (avoid heavy up- or down-scaling; your ten samples have a median smaller side near 35 px, so 32 and 40 are strong rivals to 48), then CV; ties go to the smaller S because cost grows with S² |
| Upscale interpolation | linear | linear, cubic | A/B on the proxy |
| Border crop margin | 0 px | 0, 2, 4 px at S=48 | Only if the audit shows clutter around centered signs |
| Square handling | stretch | stretch, pad with edge replicate | Only if more than 15% of images deviate from square by over 15% |

### Stage 4: denoise

**What.** One light, edge-preserving filter, applied before any contrast stretch.

**Why.** Stretch and CLAHE multiply noise, and LBP is sensitive to it. Samples 5 and 9 are visibly noisy. A filter that is too strong destroys the thin strokes that separate a 2 from a 3.

| Parameter | Start | Search | Decide by |
| --- | --- | --- | --- |
| Method | median 3×3 | none, median 3×3, bilateral, Gaussian | A/B on the proxy, scored separately on the noisy and blurred subsets |
| Bilateral sigma color | 20 | 10, 20, 40 (diameter 5, sigma space 3) | Smallest value that helps the noisy subset without hurting the blurred one |
| Gaussian sigma | 0.5 | 0.5, 0.8 | Same |
| Skip when blurred | off | on (skip if sharpness is in the bottom 20% of training) | A/B: smoothing an already blurred image only removes more detail |

## Stages 5 to 7: undo lighting, color and occlusion damage

These stages fix what the defects did to the image, but each can also do harm, so each is gated, tested alone and checked against every defect type.

### Stage 5: illumination and contrast (luminance only)

**What.** Work on the L channel of Lab so hues are untouched. Four sub-steps in a fixed order: (a) flat-field, dividing by a heavily blurred copy to remove slow lighting gradients and glare halos; (b) percentile stretch to \[0, 255\]; (c) adaptive gamma toward a target mean brightness; (d) CLAHE for local detail.

**Why this order.** Each step assumes the previous one: remove the slow component first, then fix the global range, then global brightness, then local detail. The gates keep us from over-processing healthy images, because on a 48 pixel image strong local equalization turns noise into fake edges.

| Parameter | Start | Search | Decide by |
| --- | --- | --- | --- |
| Flat-field on or off | off | on, off | A/B; most useful for uneven lighting and glare |
| Flat-field blur sigma | S/4 (12 px) | S/8, S/4, S/2 | Grid on the uneven-lighting subset |
| Stretch percentiles (low, high) | 2, 98 | low {1, 2, 5}, high {95, 98, 99} | Grid of 9; washed-out subset is the judge |
| Gamma target mean | 0.5 | 0.45, 0.5, 0.55 | Closed-form: gamma = ln(target) / ln(mean/255), clipped to \[0.5, 2.0\] |
| Gamma gate | apply if mean differs from 128 by more than 40 | 25, 40, 55 | Dark and overexposed subsets |
| CLAHE clip limit | 2.0 | 1.5, 2.0, 3.0 | Grid with tiles |
| CLAHE tile grid | 3×3 | 2×2, 3×3, 4×4 | 4×4 on a 48 px image means 12 px tiles; check noise amplification |
| CLAHE gate | apply if spread is below the 40th percentile of training | 20th, 40th, 60th | Low-contrast subset against everything else |

**How to decide.** Build an ablation ladder: B0, then add stretch, then gamma, then flat-field, then CLAHE. Each rung must pass the selection rules before the next is tried. Then sweep the parameters of the surviving rungs with the small grids above.

### Stage 6: color handling

**What.** No unconditional gray-world balance. Three options are compared: (C0) nothing, relying on hue and saturation augmentation in training; (C1) a white point estimated only from near-neutral pixels (low saturation, high brightness) and applied only when a cast is detected; (C2) cast-robust color features computed in stage 8 (Lab a\* and b\*, chromaticity).

**Why.** Gray-world assumes the image averages to gray. A blue sign filling the frame breaks that assumption, and "correcting" it erases the main cue for class 4. But sample 8 shows the opposite problem: its red ring turned orange under a cast, so hard red thresholds fail.

| Parameter | Start | Search | Decide by |
| --- | --- | --- | --- |
| Neutral-pixel saturation limit | 0.25 | 0.15, 0.25, 0.35 | Only matters for C1 |
| Neutral-pixel brightness minimum | 0.6 | 0.5, 0.65 | Only matters for C1 |
| Cast threshold | 90th percentile of training near-neutral chroma | 80th, 90th, 95th | Fewer false corrections on clean images |
| Correction strength | 1.0 | 0.5, 1.0 | A/B |

**How to decide.** Compare C0, C1 and C2 on overall F1, on class 4 F1 alone, and on the color-cast subset. Reject any option that lowers class 4 F1.

### Stage 7: occlusion handling

**What.** No pixel-threshold inpainting. A mask of "all channels below 15" traced the digits "2" and "0" in your occluded sample (the big black polygons were dark gray, not near black), so inpainting would erase the very strokes that separate 20 from 30. Instead, defend in layers: (a) L2-Hys block normalization in HOG (stage 8) limits how much any one strong edge can dominate; (b) train on real occluded images plus synthetic occluders (augmentation section); (c) only if error analysis demands it, an experimental flat-region mask that down-weights gradients inside it rather than painting over them.

**Why.** The outcome we want is features that ignore the occluder, not a repaired picture. Down-weighting is reversible and cannot invent content.

| Parameter (layer c only) | Start | Search | Decide by |
| --- | --- | --- | --- |
| Dark cutoff | V below 45 | 35, 45, 55 | Occluded subset F1 |
| Flatness (local std, 5×5) | below 6 | 4, 6, 8 | Excludes textured dark regions |
| Opening kernel | 5×5 | 3, 5 | Removes thin digit strokes from the mask |
| Minimum area | 5% of image | 3%, 5%, 8% | Keeps only polygon-sized regions |

**How to decide.** Build layer (c) only if the occluded subset scores more than 5 points below the average after layers (a) and (b). Evaluate it on the occluded subset and on the full set, and check that it does not mask dark images wholesale.

## Stages 8 and 9: features and how they are combined

Shape and gradient features carry the decision because they survive brightness changes; color is a soft supporting cue; the quality numbers tell the classifier how much to trust each cue.

### Stage 8: feature branches

Each branch is added to the previous ones one at a time (A, then A+B, then A+B+C, and so on) and kept only if it passes the selection rules. Dimensions below assume S=48.

| Branch | Computed from | Start | Search | Why it is here |
| --- | --- | --- | --- | --- |
| **A. HOG** | Stage 5 luminance | `skimage.feature.hog`, 9 orientations, 8×8 pixel cells, 2×2 cells per block, `block_norm='L2-Hys'`; 900 values | Orientations {6, 9, 12}; cell size {4, 6, 8} (4356, 1764, 900 values); block {2×2, 3×3}; `transform_sqrt` {off, on} | Best single feature for shape and digits; block normalization removes most brightness differences and limits strong occluder edges |
| **A2. Second-scale HOG** | Center crop (S minus 8 px), resized to 32×32 | 4×4 cells, 2×2 blocks | Crop margin {4, 8}; cell {4, 6} | Adds finer detail on the inner symbol without the background clutter |
| **B. Spatial LBP** | Stage 5 luminance (also test the stage 4 output) | `local_binary_pattern`, P=8, R=1, method `uniform` (10 bins), 4×4 grid of L1-normalized histograms; 160 values | (P, R) {(8,1), (8,2), (16,2)}; method {`uniform`, `nri_uniform` (59 bins for P=8)}; grid {2×2, 3×3, 4×4}; square-root of histograms {off, on} | Unchanged by monotonic brightness changes, so it helps with washed-out and dark images. Needs the denoise stage first |
| **C. Soft color grid** | Lab a\*, b\* and HSV saturation of the center crop | Downsample to 6×6 with `INTER_AREA`; 108 values | Grid {4, 6, 8}; channel set | Blurred color layout (red ring vs blue disc) without hard thresholds. Hue is not used raw because red wraps around the hue axis |
| **D. Fixed-geometry cues** | Mean a\*, b\*, saturation, L in three zones | Inner disc radius under 0.55 R, ring from 0.70 to 0.95 R, four 8×8 corner patches | Radii ±0.05 | Cheap, blur-proof cues: circle vs triangle (corner mass) and ring color. Drop if the audit shows signs are not centered and tight |
| **E. Quality vector** | Stage 2 | 5 raw numbers, standardized separately | Fixed | Lets the classifier learn "trust color less when saturation is low". Never passed through PCA |
| **F. 20-vs-30 specialist** (cascade only) | Inner core of the luminance | Central 60% of the image; HOG with 4×4 cells on the whole core and on its left half; row and column ink profiles of a locally thresholded core | Core fraction {0.5, 0.6, 0.7}; cell {3, 4, 6}; threshold {Otsu, local with block 11} | The only difference between classes 0 and 1 is the left digit (2 vs 3); finer cells and the left half isolate it |

**How to decide.** Add branches in the order above. After the last one, run drop-one ablations (remove each branch from the final set) and report the F1 loss; this ranks the branches for the report and tells us what is safe to cut if prediction time or model size becomes a problem.

### Stage 9: assemble and scale

**What.** Scale each branch so it contributes comparably, concatenate, and optionally compress with PCA. The quality vector is appended after the compression.

**Why.** An RBF-SVM uses one gamma for every feature, so a 900-value HOG block drowns a 108-value color block unless they are balanced. Skipping this step is the usual reason a good color feature appears not to help. We also avoid PCA on the quality numbers because mixing 5 columns into thousands makes rules like "if saturation is low" impossible for tree models to find.

| Parameter | Start | Search | Decide by |
| --- | --- | --- | --- |
| Branch scaling | Scale each branch so its median pairwise squared distance over a training sample is 1 | Fixed | Makes group weights interpretable |
| Group weights | All 1 | Each w from 0.25 to 4, log-uniform, 30 to 60 random trials | Random search on the proxy; then round to simple values and re-check the plateau |
| PCA | Off | Off, keep 95% variance, keep 99% variance (fit inside each fold) | CV; it must also not hurt the dark and noisy subsets |
| LDA | Not used | Revisit only after everything else | It must be fit inside each fold and tends to overfit; try only as a separate model |

## Stages 10 to 12 and training augmentation

The classifier is tuned last, on frozen features; the cascade and the ensemble are built only if the measurements justify them.

### Stage 10: classifier

**Baseline.** `SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)`. An RBF-SVM suits high-dimensional HOG and LBP vectors, and probabilities are needed later for the cascade and any ensemble.

| Model | Start | Search | Notes |
| --- | --- | --- | --- |
| RBF-SVM | C=10, gamma=`scale` | C {1, 3, 10, 30, 100}; gamma = `scale` × {0.25, 0.5, 1, 2, 4}; then ±1 step; `class_weight` {None, balanced} | `balanced` favors small classes but weighted F1 favors big ones, so test it |
| Linear SVM | C=0.1 | C {0.001, 0.01, 0.1, 1} | A cheaper check that the RBF kernel is earning its cost |
| Logistic regression | C=1 | C {0.1, 1, 10, 100} | Well-calibrated probabilities |
| HistGradientBoosting | learning rate 0.1, 31 leaf nodes | rate {0.05, 0.1}; leaves {15, 31}; L2 {0, 1}; 200 iterations | Can use the quality vector for conditional rules |
| ExtraTrees | 300 trees, `max_features='sqrt'` | `min_samples_leaf` {1, 2, 3}; depth cap {none, 20} | The depth cap also controls model file size |

**Ensemble rule.** A soft-voting ensemble of the best SVM, HistGradientBoosting and ExtraTrees is adopted only if it beats the best single model by more than the noise floor and passes the per-defect guard. Models fed the same features tend to fail on the same unreadable images, so a gain is not guaranteed.

**Packaging checks.** Seed everything with 42. Keep each committed model file under 50 MB (GitHub rejects files over 100 MB; the brief allows `.zip` or `.gz`). Pin the versions of scikit-learn, scikit-image, OpenCV (headless), NumPy and joblib in `requirements.txt`, because saved models only load reliably with the same scikit-learn version, and test `pip install -r requirements.txt` in a clean Python 3.13 environment.

### Stage 11: 20-vs-30 cascade (only if the confusion matrix demands it)

**Trigger.** Build it if confusion between classes 0 and 1 is the largest share of errors after stage 10.

**What.** Stage A is the 5-class model. When its top class is 0 or 1 (or when p(0) + p(1) is at least θ), a specialist binary SVM trained on branch F features and on class 0 and 1 images only decides between them. Combine the two opinions: p(0 | {0,1}) = α · p\_specialist + (1 − α) · p\_A(0) / (p\_A(0) + p\_A(1)).

| Parameter | Start | Search | Decide by |
| --- | --- | --- | --- |
| Routing threshold θ | top class is 0 or 1 | 0.5, 0.6, 0.7 | Overall F1 and 0-vs-1 F1 |
| Blend weight α | 1.0 | 0.5, 0.75, 1.0 | Same |
| Specialist C | 10 | 1, 10, 100 | Binary F1 on the 0/1 subset, split by defect type |

### Stage 12: output and safety

- Write `predictions.csv` with the exact header `file_name,class`, one row per `.png`, sorted by file name, integer labels 0 to 4.
- Wrap each image in `try/except`; on any failure emit the fallback class so the row still exists.
- **Optional test-time averaging.** Average probabilities over the original plus small shifts (±1 px) and mild gamma changes (0.9, 1.1). Views {1, 5, 9}. Adopt it only if it beats the noise floor and runtime is acceptable; check runtime on the Phase 0 dry run.

### Training augmentation (training folds only)

Why: the hidden set has these defects, so the model must have seen them. If your training data already contains the degraded versions, augmentation balances the defect mix and adds variants. Rules: never augment validation folds, and give every augmented copy the same group id as its source image.

| Defect | Transform | Start range (0 to 255 scale, S=48) | Calibrate against |
| --- | --- | --- | --- |
| Washout, fog | Blend with a light gray: (1 − a)·x + a·c | a from 0 to 0.6; c from 170 to 250 | Saturation and spread histograms of real washed-out images |
| Dark | Gamma plus gain | gamma 1.5 to 3.0; gain 0.5 to 1.0 | Mean V histogram |
| Overexposure | Gamma plus offset | gamma 0.4 to 0.8; offset 0 to 40 | Mean V histogram |
| Blur | Gaussian blur; short motion blur | sigma 0.5 to 1.8; motion length 3 or 5 | Laplacian variance histogram |
| Noise | Gaussian noise | sigma 2 to 12 | Visual match plus sharpness histogram |
| Color cast | Per-channel gain; small hue rotation | gain 0.75 to 1.25; hue ±20 degrees | Sample 8 (orange ring) and the audit |
| Occlusion | 1 to 3 flat dark-gray polygons (V from 15 to 50) covering at most 30% of the image, plus 0 to 2 thin dark lines | as stated | Sample 7 and the occluded subset |
| Geometry | Shift, rotate, scale | ±3 px; ±8 degrees; 0.9 to 1.1 | Audit of real position and size spread |

**Calibration method.** For each defect, overlay the histograms of the stage 2 quality numbers for augmented clean images and for real defective images, and adjust the ranges until they overlap (a Kolmogorov-Smirnov statistic under about 0.15 per metric is a workable target). This turns "how strong should the blur be" into a measurement.

**Mix.** Keep every original; add 3 augmented copies per image with 1 or 2 defects each, drawn in proportion to the defect mix seen in the real data. Ablate each transform and keep it only if it raises F1 on its matching defect subset without lowering the others.

## Schedule

Tuning finishes before the Nov 26 dry run, which leaves Nov 27 to Dec 9 for augmentation, the cascade and freezing the final model.

&#91;embedded content: schedule · 13 rows, Oct 27 to Dec 13\]

The dates from the brief are Nov 26 (dry run), Dec 10 (final deadline), Dec 12 (extension, 2 to 4 PM) and Dec 13 (discussion); the blocks between are our own targets. Submit v1 by Nov 24 so the dry run's errors arrive with two days to spare, and push the final version on Dec 9 so that Dec 10 is only a safety margin.

## Defense, the two-hour extension and open questions

Build the code so every stage can be explained in one sentence and every parameter changed in one place; that serves the discussion and the surprise extension equally.

### Defense readiness

For each stage keep four things together: the one-line reason, the chosen value, its sensitivity plot and its ablation row. The experiment log produces all four. Rehearse the likely questions: why this color space, why L2-Hys, why S=48, why no gray-world, why an SVM, what the confusion matrix shows, and what happens on defects the model has not seen.

### Extension readiness

The extension document is unknown by design, so prepare for change instead of for a guess.

- One config file holds every parameter; no magic numbers inside functions.
- Each stage is a pure function with one input and one output, with a small unit test.
- `train.py` retrains from the data folder in minutes; `eval.py` prints weighted F1, per-class and per-defect scores and the confusion matrix on the frozen folds.
- The augmentation generator takes a list of defect functions, so a new defect is one function.
- The class list is read from the data, so a sixth class means a new folder and a retrain.
- **Rehearsal.** Before Dec 8, give yourselves two hours to handle a mock extension (for example rotated test images, or a sixth class) and write down what broke.

### Open questions we still need answered

- [ ] How are the degraded versions organized, and is there a base-image or track id? This sets the grouping key in Step 0.
- [ ] How many images are there in total and per class?
- [ ] Is the technical report due with the final submission or later?
- [ ] How many people are on the team, and who owns which stage?
- [ ] Is there a runtime limit for `predict.py` on the hidden set? It affects test-time averaging and the ensemble.
- [ ] Is a small multilayer perceptron allowed? The plan does not need one; ask your TA only if you want to try it.
