
import cv2
import os
import numpy as np

# Input images
real_path = "data/sample/BG_00.png"
cad_path = "data/sample/FG_00.png"

# Read images
real = cv2.imread(real_path)
cad = cv2.imread(cad_path)

if real is None or cad is None:
    raise FileNotFoundError("Could not load BG_00.png or FG_00.png")

# Convert to grayscale
real_gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
cad_gray = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY)

# Detect and describe features
orb = cv2.ORB_create(nfeatures=5000)

kp1, des1 = orb.detectAndCompute(real_gray, None)
kp2, des2 = orb.detectAndCompute(cad_gray, None)

if des1 is None or des2 is None:
    raise RuntimeError("Not enough image features detected")

# Match features
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
pairs = matcher.knnMatch(des1, des2, k=2)

good = []
for pair in pairs:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)

print("Real image keypoints:", len(kp1))
print("CAD image keypoints:", len(kp2))
print("Good matches:", len(good))

if len(good) < 10:
    raise RuntimeError(
        "Too few matches. Automatic alignment may not work reliably."
    )

# Estimate transformation from real image to CAD image
src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

if H is None:
    raise RuntimeError("Could not calculate image alignment")

inliers = int(inlier_mask.sum())
print("RANSAC inliers:", inliers, "/", len(good))

# Align real photograph with CAD image
height, width = cad.shape[:2]
aligned = cv2.warpPerspective(real, H, (width, height))

os.makedirs("outputs", exist_ok=True)

# Save alignment results
cv2.imwrite("outputs/aligned_real.png", aligned)

matches_image = cv2.drawMatches(
    real, kp1, cad, kp2, good[:100], None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)
cv2.imwrite("outputs/registration_matches.png", matches_image)

comparison = np.hstack((cad, aligned))
cv2.imwrite("outputs/registration_comparison.png", comparison)

print("Saved alignment results in outputs/")
