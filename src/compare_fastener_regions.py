
import cv2
import numpy as np
import csv
import os

REFERENCE = "data/sample/BG_00.png"

TEST_IMAGES = [
    "data/sample/BG_00_TestImage.png",
    "data/sample/BG_00_TestImage2.png",
    "data/sample/BG_00_TestImage3.png"
]

# Corrected approximate fastener centres.
# Format: (name, x, y)
FASTENERS = [
    ("Top-left", 1545, 1050),
    ("Top-right", 2820, 1030),
    ("Centre", 2180, 1570),
    ("Bottom-left", 1660, 2045),
    ("Bottom-right", 2685, 2000)
]

ROI_SIZE = 320
OUTPUT_DIR = "outputs/region_checks"

reference = cv2.imread(REFERENCE)

if reference is None:
    raise FileNotFoundError("Reference photograph not found")

height, width = reference.shape[:2]

os.makedirs(OUTPUT_DIR, exist_ok=True)

all_results = []

for path in TEST_IMAGES:

    test = cv2.imread(path)

    if test is None or test.shape != reference.shape:
        print("Skipping invalid image:", path)
        continue

    annotated = test.copy()
    diff_view = np.zeros_like(test)

    print("\nIMAGE:", os.path.basename(path))

    for name, cx, cy in FASTENERS:

        half = ROI_SIZE // 2

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(width, cx + half)
        y2 = min(height, cy + half)

        ref_roi = reference[y1:y2, x1:x2]
        test_roi = test[y1:y2, x1:x2]

        # Compare corresponding image regions.
        diff = cv2.absdiff(ref_roi, test_roi)
        gray_diff = cv2.cvtColor(
            diff, cv2.COLOR_BGR2GRAY
        )

        mean_difference = float(np.mean(gray_diff))
        changed_fraction = float(
            np.mean(gray_diff > 20)
        )

        all_results.append([
            os.path.basename(path),
            name,
            round(mean_difference, 3),
            round(changed_fraction, 4)
        ])

        print(
            f"{name:12} "
            f"Mean difference: {mean_difference:7.3f} "
            f"Changed pixels: {changed_fraction:.4f}"
        )

        # Draw inspection region.
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            4
        )

        cv2.putText(
            annotated,
            name,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            3
        )

        diff_view[y1:y2, x1:x2] = diff

    filename = os.path.basename(path).replace(".png", "")

    cv2.imwrite(
        f"{OUTPUT_DIR}/{filename}_regions.png",
        annotated
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/{filename}_differences.png",
        diff_view
    )

# Save CSV report, with fallback if the original is locked.
csv_path = f"{OUTPUT_DIR}/region_comparison.csv"

try:
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Image",
            "Fastener",
            "Mean_Absolute_Difference",
            "Changed_Pixel_Fraction"
        ])
        writer.writerows(all_results)

    print("\nSaved report:", csv_path)

except PermissionError:
    fallback_path = f"{OUTPUT_DIR}/region_comparison_new.csv"

    with open(fallback_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Image",
            "Fastener",
            "Mean_Absolute_Difference",
            "Changed_Pixel_Fraction"
        ])
        writer.writerows(all_results)

    print("\nOriginal CSV is locked.")
    print("Saved report instead:", fallback_path)

print("\nInspection images saved successfully.")
