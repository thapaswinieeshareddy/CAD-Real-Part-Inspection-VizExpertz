
import cv2
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs" / "mask_overlays"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load component mapping
with open(DATA / "0000.json", "r", encoding="utf-8") as f:
    mapping = json.load(f)["Mask_00_00.bmp"]

# Load mask
mask_image = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_COLOR
)

if mask_image is None:
    raise FileNotFoundError("Mask image not found")

# Stencil IDs are encoded in the red channel.
labels = mask_image[:, :, 2]

# Generate consistent colors for all component IDs.
rng = np.random.default_rng(42)
palette = {}

for item in mapping:
    palette[item["StencilValue"]] = tuple(
        int(v) for v in rng.integers(60, 256, size=3)
    )

test_images = [
    "BG_00.png",
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

for filename in test_images:

    image = cv2.imread(
        str(DATA / filename),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        print("Could not load:", filename)
        continue

    # Ignore alpha for visualization.
    image = image[:, :, :3].copy()

    if image.shape[:2] != labels.shape:
        print("Dimension mismatch:", filename)
        continue

    # Create colored segmentation overlay.
    colored_mask = np.zeros_like(image)

    for stencil, color in palette.items():
        colored_mask[labels == stencil] = color

    # Overlay only labeled mask pixels.
    overlay = image.copy()

    foreground = labels > 0

    overlay[foreground] = cv2.addWeighted(
        image[foreground],
        0.60,
        colored_mask[foreground],
        0.40,
        0
    )

    # Draw component boundaries.
    for item in mapping:
        stencil = item["StencilValue"]
        name = item["Name"]

        binary = (labels == stencil).astype(np.uint8)

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        color = palette[stencil]

        cv2.drawContours(
            overlay,
            contours,
            -1,
            color,
            2
        )

    output_path = OUTPUT / f"overlay_{filename}"

    cv2.imwrite(str(output_path), overlay)

    print("Saved:", output_path)

print("\nAll overlays generated successfully!")
