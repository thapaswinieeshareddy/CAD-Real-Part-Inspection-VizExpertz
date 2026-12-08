
import json
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"

JSON_PATH = DATA / "0000.json"
MASK_PATH = DATA / "Mask_00_00.bmp"

# Load JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

components = data["Mask_00_00.bmp"]

# Load mask
mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_COLOR)

if mask is None:
    raise FileNotFoundError(MASK_PATH)

# BGR=(0, 0, value), so inspect the red channel.
stencil_mask = mask[:, :, 2]

print("\n========== COMPONENT MAPPING REPORT ==========\n")

present = 0
missing = 0

for component in components:
    name = component["Name"]
    value = component["StencilValue"]

    pixel_count = int(np.count_nonzero(stencil_mask == value))

    if pixel_count > 0:
        present += 1
        ys, xs = np.where(stencil_mask == value)

        bbox = (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max())
        )

        status = "FOUND"

        print(
            f"{name:55} | ID={value:2} | "
            f"Pixels={pixel_count:8} | BBox={bbox} | {status}"
        )
    else:
        missing += 1
        print(
            f"{name:55} | ID={value:2} | "
            f"Pixels=0 | NOT FOUND"
        )

print("\n========== SUMMARY ==========")
print("Total components:", len(components))
print("Found in mask:", present)
print("Not found in mask:", missing)
print("Background pixels:", np.count_nonzero(stencil_mask == 0))
