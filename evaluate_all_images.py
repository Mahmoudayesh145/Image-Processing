"""
Evaluate the final model over all 6,960 images and produce model_accuracy_breakdown.txt
with simple, plain-language breakdown per class.
"""

from pathlib import Path
import numpy as np
from tqdm import tqdm
from predict import load_submission_bundle, sanitize_input_image, extract_features_single

DATA_DIR = Path("Training Set")
OUTPUT_TXT = Path("model_accuracy_breakdown.txt")

CLASS_NAMES = {
    0: "Class 0 (Speed Limit 20)",
    1: "Class 1 (Speed Limit 30)",
    2: "Class 2 (No Heavy Trucks)",
    3: "Class 3 (Priority at Intersection)",
    4: "Class 4 (Go Straight)",
}


def main():
    print("Loading final production model from model.zip...")
    bundle = load_submission_bundle()
    primary_clf = bundle["primary_clf"]
    specialist_clf = bundle["specialist_clf"]
    alpha = bundle.get("alpha", 0.75)

    stats = {}
    total_images_all = 0
    total_correct_all = 0

    for c in range(5):
        c_dir = DATA_DIR / str(c)
        png_files = sorted(c_dir.glob("*.png"))
        n_total = len(png_files)
        total_images_all += n_total

        correct_count = 0
        mistakes = {other_c: 0 for other_c in range(5) if other_c != c}

        print(f"Evaluating {CLASS_NAMES[c]} ({n_total} images)...")
        for f in tqdm(png_files, desc=f"Class {c}", leave=False):
            img = sanitize_input_image(f)
            if img is None:
                pred = 1  # fallback
            else:
                X_prim, X_f = extract_features_single(img, bundle)
                probs = primary_clf.predict_proba(X_prim)[0]
                top_c = int(np.argmax(probs))

                if top_c in (0, 1):
                    p0 = probs[0]
                    p1 = probs[1]
                    sum_01 = p0 + p1
                    p_A_0_given_01 = p0 / max(sum_01, 1e-6)
                    prob_spec_0 = specialist_clf.predict_proba(X_f)[0, 0]
                    p_blended_0 = alpha * prob_spec_0 + (1.0 - alpha) * p_A_0_given_01
                    pred = 0 if p_blended_0 >= 0.50 else 1
                else:
                    pred = top_c

            if pred == c:
                correct_count += 1
            else:
                mistakes[pred] += 1

        total_correct_all += correct_count
        stats[c] = {
            "total": n_total,
            "correct": correct_count,
            "wrong": n_total - correct_count,
            "mistakes": mistakes,
        }

    # Format output text file
    lines = []
    lines.append("=" * 70)
    lines.append("TRAFFIC SIGN RECOGNITION — FINAL MODEL ACCURACY BREAKDOWN")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"OVERALL SUMMARY:")
    lines.append(f"Total Images Evaluated: {total_images_all}")
    lines.append(f"Total Correct:          {total_correct_all} out of {total_images_all}")
    lines.append(f"Overall Accuracy:       {(total_correct_all / total_images_all) * 100:.2f}%")
    lines.append(f"Total Errors:           {total_images_all - total_correct_all}")
    lines.append("")
    lines.append("-" * 70)
    lines.append("PER-CLASS DETAILED BREAKDOWN:")
    lines.append("-" * 70)

    for c in range(5):
        st = stats[c]
        pct = (st["correct"] / st["total"]) * 100
        lines.append("")
        lines.append(f"{CLASS_NAMES[c]}:")
        lines.append(f"  Got {st['correct']} out of {st['total']} images correct ({pct:.2f}%).")
        if st["wrong"] == 0:
            lines.append("  Wrong images: 0 (100% Perfect!)")
        else:
            wrong_details = []
            for other_c, cnt in st["mistakes"].items():
                if cnt > 0:
                    wrong_details.append(f"{cnt} were misclassified as {CLASS_NAMES[other_c]}")
            lines.append(f"  The wrong {st['wrong']} were:")
            for d in wrong_details:
                lines.append(f"    - {d}")

    lines.append("")
    lines.append("=" * 70)

    content = "\n".join(lines)
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\nBreakdown written to {OUTPUT_TXT}:")
    print(content)


if __name__ == "__main__":
    main()
