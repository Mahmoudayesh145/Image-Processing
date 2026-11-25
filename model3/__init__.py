"""
model3 package
Pure Classical Computer Vision & Machine Learning Pipeline (OpenCV + scikit-learn).
Features 6,267-dim multi-view representation across 3 specialist branches:
  - Branch A (Digit/Scale Specialist): Aspect-padded + Color-Balanced Luminance & Scale robustness
  - Branch B (Occlusion/Weather Specialist): Physical foliage, buildings, graffiti, rain, glare & tilt robustness
  - Branch C (Stage-2 20-vs-30 Digit Specialist): Fine 4x4-cell OpenCV HOG + Otsu Ink Projections
"""
