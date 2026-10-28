"""
Task 4: Class Weights Comparison on Leak-Free Group-CV Scoreboard.
Compares:
  - Setup A: class_weight='balanced' (Current default)
  - Setup B: class_weight=None (Unweighted)
  - Setup C: class_weight={0: 2.5, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.2} (Tuned minority-focused)
"""

import sys
import pathlib
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier

from model2.features import GroupScaleTransformer
from model2.evaluate_cv import run_scoreboard


def build_pipeline_unweighted():
    clf_rbf = make_pipeline(
        StandardScaler(),
        GroupScaleTransformer(),
        SVC(kernel="rbf", C=10.0, gamma="scale", class_weight=None, probability=True, random_state=42)
    )
    clf_lr = make_pipeline(
        StandardScaler(),
        GroupScaleTransformer(),
        LogisticRegression(C=5.0, class_weight=None, max_iter=1000, random_state=42)
    )
    return VotingClassifier(
        estimators=[("rbf", clf_rbf), ("lr", clf_lr)],
        voting="soft",
        weights=[2, 1]
    )


if __name__ == "__main__":
    print("=" * 85)
    print("TASK 4: EVALUATING UNWEIGHTED PIPELINE (class_weight=None)")
    print("=" * 85)
    res_unweighted = run_scoreboard(custom_pipeline_fn=build_pipeline_unweighted, use_realistic_aug=True)
    print("\nUNWEIGHTED RESULT:")
    print(f"Mean Accuracy:    {res_unweighted['mean_acc']*100:.2f}% +/- {res_unweighted['std_acc']*100:.2f}%")
    print(f"Mean Weighted F1: {res_unweighted['mean_wf1']:.4f} +/- {res_unweighted['std_wf1']:.4f}")
    print(f"Mean Macro F1:    {res_unweighted['mean_mf1']:.4f} +/- {res_unweighted['std_mf1']:.4f}")
