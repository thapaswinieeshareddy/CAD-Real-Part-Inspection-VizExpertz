
import cv2
import json
import csv
import numpy as np
import os

REAL_PATH = "data/sample/BG_00.png"
MASK_PATH = "data/sample/Mask_00_00.bmp"
JSON_PATH = "data/sample/0000.json"
MATRIX_PATH = "outputs/alignment_matrix.npy"

real = cv2.imread(REAL_PATH)
mask = cv2.imread(MASK_PATH)
H = np.load(MATRIX_PATH)

if real is None or mask is None:
    raise FileNotFoundError("Could not load photograph or mask")

with open(JSON_PATH, "r") as f:
    data = json.load(f)

parts = next(iter(data.values()))
labels = mask[:, :, 2]

height, width = real.shape[:2]

warped = cv2.warpPerspective(
    labels, H, (width, height),
    flags=cv2.INTER_NEAREST
)

result = real.copy()
legend = []

for part in parts:
    value = int(part["StencilValue"])
    name = part["Name"]

    binary = np.uint8(warped == value) * 255
    area = int(cv2.countNonZero(binary))

    if area == 0:
        legend.append([value, name, 0, "NO MASK PIXELS"])
        continue

    # Unique colour for each component
    hue = (value * 37) % 180
    color_hsv = np.uint8([[[hue, 220, 255]]])
    color = tuple(
        int(x) for x in
        cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
    )

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(result, contours, -1, color, 3)

    moments = cv2.moments(binary)
    if moments["m00"] > 0:
        x = int(moments["m10"] / moments["m00"])
        y = int(moments["m01"] / moments["m00"])
        cv2.putText(
            result, str(value), (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            color, 2, cv2.LINE_AA
        )

    legend.append([value, name, area, "HAS MASK PIXELS"])

os.makedirs("outputs", exist_ok=True)

cv2.imwrite("outputs/component_boundaries.png", result)

with open("outputs/component_legend.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Label ID", "Component", "Pixel Area", "Mask Status"])
    writer.writerows(legend)

print("Saved outputs/component_boundaries.png")
print("Saved outputs/component_legend.csv")
print("\nComponent mask summary:")

for row in legend:
    print(row[0], row[1], "Area:", row[2], row[3])
