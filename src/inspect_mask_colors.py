
import cv2
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MASK_PATH = PROJECT_DIR / "data" / "sample" / "Mask_00_00.bmp"

mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_UNCHANGED)

if mask is None:
    raise FileNotFoundError(f"Mask not found: {MASK_PATH}")

print("Mask shape:", mask.shape, flush=True)
print("Starting color analysis...", flush=True)

colors, counts = np.unique(
    mask.reshape(-1, 3),
    axis=0,
    return_counts=True
)

print("Total unique colors:", len(colors), flush=True)

order = np.argsort(counts)[::-1]

print("\nTop 50 colors:", flush=True)

for index in order[:50]:
    b, g, r = colors[index]
    print(
        f"BGR=({b},{g},{r}) "
        f"Pixels={counts[index]}",
        flush=True
    )

print("\nAnalysis completed!", flush=True)
