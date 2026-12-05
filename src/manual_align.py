
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

REAL_PATH = "data/sample/BG_00.png"
CAD_PATH = "data/sample/FG_00.png"

real = cv2.imread(REAL_PATH)
cad = cv2.imread(CAD_PATH)

if real is None or cad is None:
    raise FileNotFoundError("Could not load input images")

def select_corners(image, title):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 8))
    plt.imshow(rgb)
    plt.title(
        title + "\nClick: TOP-LEFT, TOP-RIGHT, "
        "BOTTOM-RIGHT, BOTTOM-LEFT. Then press Enter."
    )
    points = plt.ginput(4, timeout=0)
    plt.close()

    if len(points) != 4:
        raise ValueError("Please select exactly four corners")

    return np.float32(points)

print("Select the four corners of the FRONT FACE in the REAL photo.")
real_points = select_corners(real, "REAL PHOTO")

print("Now select the SAME four corners in the CAD image.")
cad_points = select_corners(cad, "CAD REFERENCE")

# Transform CAD coordinates into real-photo coordinates
H = cv2.getPerspectiveTransform(cad_points, real_points)

# Save the transformation for later use
np.save("outputs/alignment_matrix.npy", H)

# Load the CAD component mask
mask = cv2.imread("data/sample/Mask_00_00.bmp")

if mask is None:
    raise FileNotFoundError("Component mask not found")

# The component IDs are stored in the red channel
labels = mask[:, :, 2]

# Transfer component labels into real-photo coordinates
warped_labels = cv2.warpPerspective(
    labels,
    H,
    (real.shape[1], real.shape[0]),
    flags=cv2.INTER_NEAREST,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=0
)

cv2.imwrite("outputs/aligned_component_labels.png", warped_labels)

# Create a coloured visualization of transferred component labels
colored = cv2.applyColorMap(warped_labels, cv2.COLORMAP_JET)

# Keep only pixels belonging to a component
component_pixels = warped_labels > 0

# Blend component colours with the real photograph
overlay = real.copy()
overlay[component_pixels] = cv2.addWeighted(
    real, 0.55, colored, 0.45, 0
)[component_pixels]

cv2.imwrite("outputs/component_overlay_on_photo.png", overlay)

print("Saved coloured component overlay.")


print("Saved alignment matrix and transferred component labels.")


height, width = real.shape[:2]

aligned_cad = cv2.warpPerspective(cad, H, (width, height))

# Create a visual overlay using CAD edges
cad_gray = cv2.cvtColor(aligned_cad, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(cad_gray, 50, 150)

overlay = real.copy()
overlay[edges > 0] = (0, 255, 0)

os.makedirs("outputs", exist_ok=True)

cv2.imwrite("outputs/manual_aligned_cad.png", aligned_cad)
cv2.imwrite("outputs/manual_alignment_overlay.png", overlay)

print("Manual alignment saved.")
print("Check outputs/manual_alignment_overlay.png")
