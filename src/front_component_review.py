
import cv2
import json
import numpy as np
import os

real = cv2.imread("data/sample/BG_00.png")
mask = cv2.imread("data/sample/Mask_00_00.bmp")
H = np.load("outputs/alignment_matrix.npy")

with open("data/sample/0000.json", "r") as f:
    data = json.load(f)

parts = next(iter(data.values()))
labels = mask[:, :, 2]

h, w = real.shape[:2]

warped = cv2.warpPerspective(
    labels, H, (w, h),
    flags=cv2.INTER_NEAREST
)

# Front-facing fastener candidates
target_ids = [22, 23, 24, 25, 26]

crops = []

for part in parts:
    value = int(part["StencilValue"])

    if value not in target_ids:
        continue

    name = part["Name"]
    binary = np.uint8(warped == value) * 255

    points = cv2.findNonZero(binary)

    if points is None:
        print(value, name, "No projected pixels")
        continue

    x, y, bw, bh = cv2.boundingRect(points)

    # Expand the crop around the component
    pad = 35
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)

    crop = real[y1:y2, x1:x2].copy()

    local_mask = binary[y1:y2, x1:x2]
    contours, _ = cv2.findContours(
        local_mask, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(crop, contours, -1, (0, 255, 0), 2)

    cv2.putText(
        crop, f"ID {value}: {name[:22]}",
        (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (0, 255, 255), 1
    )

    crop = cv2.resize(crop, (220, 220))
    crops.append(crop)

if not crops:
    raise RuntimeError("No front fastener regions found")

sheet = np.zeros((220, 220 * len(crops), 3), dtype=np.uint8)

for i, crop in enumerate(crops):
    sheet[:, i * 220:(i + 1) * 220] = crop

os.makedirs("outputs", exist_ok=True)
cv2.imwrite("outputs/front_component_review.png", sheet)

print("Saved outputs/front_component_review.png")
print("Review the five front fastener regions.")
