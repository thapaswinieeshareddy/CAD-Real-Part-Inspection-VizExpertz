
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"

files = [
    "BG_00.png",
    "FG_00.png",
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

print("\n========== IMAGE CHANNEL ANALYSIS ==========")

for filename in files:
    path = DATA / filename

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        print("Could not load:", filename)
        continue

    print(f"\nFILE: {filename}")

    # RGB channel statistics
    for channel, name in enumerate(["Blue", "Green", "Red"]):
        values = image[:, :, channel]

        print(
            f"{name}: min={values.min()}, "
            f"max={values.max()}, "
            f"mean={values.mean():.2f}"
        )

    # Alpha channel statistics
    if image.shape[2] == 4:
        alpha = image[:, :, 3]

        values, counts = np.unique(
            alpha, return_counts=True
        )

        print("Alpha min:", alpha.min())
        print("Alpha max:", alpha.max())
        print("Unique alpha values:", len(values))
        print("Transparent pixels:", np.count_nonzero(alpha == 0))
        print("Opaque pixels:", np.count_nonzero(alpha == 255))
        print("Other alpha pixels:", np.count_nonzero(
            (alpha > 0) & (alpha < 255)
        ))

print("\nAnalysis completed!")
