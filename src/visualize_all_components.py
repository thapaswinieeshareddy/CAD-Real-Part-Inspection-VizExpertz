
import json
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

with open(DATA / "0000.json", "r", encoding="utf-8") as f:
    mapping = json.load(f)["Mask_00_00.bmp"]

mask = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_COLOR
)

if mask is None:
    raise FileNotFoundError("Could not load mask")

# Stencil values are stored in the red channel.
labels = mask[:, :, 2]

# Color-coded visualization
preview = np.zeros(
    (labels.shape[0], labels.shape[1], 3),
    dtype=np.uint8
)

rng = np.random.default_rng(42)

print("\n========== CONNECTED COMPONENT REPORT ==========")

for item in mapping:
    stencil = item["StencilValue"]
    name = item["Name"]

    binary = (labels == stencil).astype(np.uint8)

    count, component_labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    # Exclude background label 0.
    regions = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]
        regions.append((int(area), int(x), int(y),
                        int(w), int(h)))

    regions.sort(reverse=True)

    color = rng.integers(60, 256, size=3).tolist()
    preview[binary == 1] = color

    print(f"\n{name} | ID={stencil}")
    print("Connected regions:", len(regions))

    for area, x, y, w, h in regions[:5]:
        print(
            f"  Area={area}, "
            f"BoundingBox=({x},{y},{w},{h})"
        )

# Save visualization
preview_path = OUTPUT / "all_components_mask.png"

cv2.imwrite(str(preview_path), preview)

print("\nVisualization saved:", preview_path)
