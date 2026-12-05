
import cv2
import numpy as np
import csv
import os

REFERENCE_PATH = "data/sample/BG_00.png"
MASK_PATH = "data/sample/Mask_00_00.bmp"
MATRIX_PATH = "outputs/alignment_matrix.npy"

TEST_IMAGES = [
    "data/sample/BG_00_TestImage.png",
    "data/sample/BG_00_TestImage2.png",
    "data/sample/BG_00_TestImage3.png"
]

# IDs of the five front-facing fasteners
TARGET_IDS = [22, 23, 24, 25, 26]

NAMES = {
    22: "Top-left fastener",
    23: "Top-right fastener",
    24: "Centre fastener",
    25: "Bottom-left fastener",
    26: "Bottom-right fastener"
}

reference = cv2.imread(REFERENCE_PATH)
mask = cv2.imread(MASK_PATH)
H = np.load(MATRIX_PATH)

if reference is None or mask is None:
    raise FileNotFoundError("Reference image or mask not found")

gray_reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

# Transfer CAD labels to photograph coordinates
labels = mask[:, :, 2]

warped_labels = cv2.warpPerspective(
    labels,
    H,
    (reference.shape[1], reference.shape[0]),
    flags=cv2.INTER_NEAREST
)

os.makedirs("outputs/inspection", exist_ok=True)

results = []

for image_path in TEST_IMAGES:
    test = cv2.imread(image_path)

    if test is None:
        print("Could not read:", image_path)
        continue

    if test.shape != reference.shape:
        print("Skipping different image dimensions:", image_path)
        continue

    gray_test = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
    annotated = test.copy()

    for component_id in TARGET_IDS:
        component_mask = np.uint8(
            warped_labels == component_id
        ) * 255

        points = cv2.findNonZero(component_mask)

        if points is None:
            print("No mask region for ID:", component_id)
            continue

        x, y, w, h = cv2.boundingRect(points)

        # Include a small surrounding area
        pad = 15
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(reference.shape[1], x + w + pad)
        y2 = min(reference.shape[0], y + h + pad)

        ref_crop = gray_reference[y1:y2, x1:x2]
        test_crop = gray_test[y1:y2, x1:x2]

        local_mask = component_mask[y1:y2, x1:x2] > 0

        ref_pixels = ref_crop[local_mask].astype(np.float32)
        test_pixels = test_crop[local_mask].astype(np.float32)

        # Compare brightness and texture in the component region
        mae = float(np.mean(np.abs(ref_pixels - test_pixels)))

        if np.std(ref_pixels) > 0 and np.std(test_pixels) > 0:
            correlation = float(
                np.corrcoef(ref_pixels, test_pixels)[0, 1]
            )
        else:
            correlation = 0.0

        results.append([
            os.path.basename(image_path),
            component_id,
            NAMES[component_id],
            round(correlation, 4),
            round(mae, 2)
        ])

        cv2.rectangle(
            annotated, (x1, y1), (x2, y2),
            (0, 255, 255), 3
        )

        label_text = f"ID {component_id} Corr:{correlation:.2f}"

        cv2.putText(
            annotated, label_text,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

    output_name = os.path.basename(image_path).replace(".png", "_analysis.png")

    cv2.imwrite(
        os.path.join("outputs/inspection", output_name),
        annotated
    )

# Save comparison report
csv_path = "outputs/inspection/comparison_report.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Image", "Component_ID", "Component",
        "Correlation", "Mean_Absolute_Difference"
    ])
    writer.writerows(results)

print("\nINSPECTION COMPARISON")
print("-" * 65)

for row in results:
    print(
        f"{row[0]:28} ID {row[1]:2} "
        f"Correlation: {row[3]:.4f} "
        f"Difference: {row[4]:.2f}"
    )

print("\nReport saved:", csv_path)
print("Annotated images saved in outputs/inspection/")
