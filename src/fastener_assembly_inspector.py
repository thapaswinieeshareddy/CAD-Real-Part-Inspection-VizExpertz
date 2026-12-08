
import cv2
import json
import numpy as np
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs" / "assembly_inspection"

OUTPUT.mkdir(parents=True, exist_ok=True)

reference = cv2.imread(
    str(DATA / "BG_00.png"),
    cv2.IMREAD_COLOR
)

mask = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_COLOR
)

labels = mask[:, :, 2]

# IDs 10 and 24 belong to the upper-right
# fastener assembly.
assembly_ids = [10, 24]

assembly_mask = np.isin(
    labels, assembly_ids
).astype(np.uint8)

# Expand region to include surrounding context.
kernel = np.ones((51, 51), np.uint8)

assembly_mask = cv2.dilate(
    assembly_mask, kernel, iterations=1
)

ys, xs = np.where(assembly_mask > 0)

if len(xs) == 0:
    raise RuntimeError("Assembly region not found")

padding = 20

x1 = max(0, int(xs.min()) - padding)
y1 = max(0, int(ys.min()) - padding)
x2 = min(reference.shape[1], int(xs.max()) + padding + 1)
y2 = min(reference.shape[0], int(ys.max()) + padding + 1)

reference_crop = reference[y1:y2, x1:x2]

test_files = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

results = []

for filename in test_files:

    test = cv2.imread(
        str(DATA / filename),
        cv2.IMREAD_COLOR
    )

    # Use the previously generated registration function.
    from component_difference_analysis import align_image

    aligned, matches, inliers, ratio = align_image(
        reference, test
    )

    test_crop = aligned[y1:y2, x1:x2]

    # Compare only the assembly ROI.
    difference = cv2.absdiff(
        reference_crop, test_crop
    )

    gray = cv2.cvtColor(
        difference, cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    region = assembly_mask[y1:y2, x1:x2] > 0

    changed = gray > 30

    changed_percent = (
        np.count_nonzero(changed & region)
        / max(1, np.count_nonzero(region))
    ) * 100

    # Save a three-panel inspection image.
    comparison = cv2.hconcat([
        reference_crop,
        test_crop,
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    ])

    cv2.imwrite(
        str(OUTPUT / f"assembly_{filename}"),
        comparison
    )

    results.append({
        "test_image": filename,
        "assembly_ids": "10,24",
        "changed_percent": round(changed_percent, 2),
        "matches": matches,
        "inliers": inliers,
        "inlier_ratio": round(ratio, 4),
        "status": "REVIEW"
    })

    print(
        filename,
        "| Assembly change:",
        round(changed_percent, 2),
        "%"
    )

with open(
    OUTPUT / "assembly_report.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\nAssembly inspection completed.")
print("Output folder:", OUTPUT)
