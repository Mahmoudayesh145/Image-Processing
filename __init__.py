"""
model3 package
Pure Classical Computer Vision & Machine Learning Pipeline (OpenCV + scikit-learn).
Features 7,876-dim multi-view representation across 5 specialist branches:
  - Branch A (Digit/Scale SVM+LR): Aspect-padded + Color-Balanced Luminance & Scale robustness
  - Branch B (Occlusion/Weather SVM+LR): Physical occlusions, boxes, foliage, graffiti, glare & sensor robustness
  - Branch T (Semantic Tree Specialist): HistGB + ExtraTrees on radial/quadrant occlusion cues & PCA(HOG)
  - Branch C (Stage-2 20-vs-30 SVM+LR): Equalized fine 4x4 HOG + glare-immune high-pass left digit projections
  - Branch CT (Stage-2 20-vs-30 Tree): HistGB on stroke asymmetries & PCA(HOG)
"""
