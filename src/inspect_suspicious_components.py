
import cv2
import numpy as np
import json
from pathlib import Path

from component_difference_analysis import align_image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs" / "suspicious_components"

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

selected_ids = [10, 24, 25]

test_files = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

with open(DATA / "0000.json", encoding="utf-8") as f:
    mapping = json.load(f)["Mask_00_00.bmp"]

names = {
    item["StencilValue"]: item["Name"]
    for item in mapping
}

for stencil in selected_ids:

    binary = (labels == stencil).astype(np.uint8)

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if count <= 1:
        print("No mask region for ID:", stencil)
        continue

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    x, y, w, h, area = stats[largest]

    if area < 100:
        print("Insufficient region:", stencil)
        continue

    padding = 40

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(reference.shape[1], x + w + padding)
    y2 = min(reference.shape[0], y + h + padding)

    ref_crop = reference[y1:y2, x1:x2]

    for filename in test_files:

        test = cv2.imread(
            str(DATA / filename),
            cv2.IMREAD_COLOR
        )

        aligned, _, _, _ = align_image(reference, test)

        test_crop = aligned[y1:y2, x1:x2]

        difference = cv2.absdiff(
            ref_crop, test_crop
        )

        combined = cv2.hconcat([
            ref_crop,
            test_crop,
            difference
        ])

        output_name = (
            f"ID_{stencil}_{filename}"
        )

        cv2.imwrite(
            str(OUTPUT / output_name),
            combined
        )

    print(
        f"Completed ID {stencil}: "
        f"{names[stencil]} | Area={area}"
    )

print("\nAll suspicious component crops generated.")
