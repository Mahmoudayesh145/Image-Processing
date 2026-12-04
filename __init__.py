"""
model3 package
Pure Classical Computer Vision & Machine Learning Pipeline (OpenCV + scikit-learn).
Features 11,922-dim multi-view representation across specialist branches:
  - Branch B  (Occlusion/Weather SVM+LR): Physical occlusions, boxes, foliage, glare & sensor robustness
  - Branch T  (Semantic Tree Specialist): HistGB + ExtraTrees on semantic/color/loop/triangle cues & PCA(HOG)
  - Branch M  (Hellinger-L2 MLP+LR): Smooth non-linear neural + balanced linear specialist
  - Branch C  (Stage-2 20-vs-30 SVM+LR): Fine 4x4 HOG + adaptive threshold + loop topology
  - Branch CT (Stage-2 20-vs-30 Tree+MLP): HistGB + MLP on stroke asymmetries & adaptive digit cues
  - Branch S12 (Stage-2 30-vs-No-Trucks): Inner Lab a* 4x4 HOG + red-excess profiles
"""
