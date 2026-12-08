
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

extensions = {".png", ".jpg", ".jpeg", ".bmp"}

print("\n========== DATASET IMAGE INVENTORY ==========\n")

for path in sorted(DATA.rglob("*")):
    if path.suffix.lower() not in extensions:
        continue

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        print("Could not read:", path)
        continue

    print(f"\nFile: {path.relative_to(ROOT)}")
    print("Dimensions:", image.shape)
    print("Data type:", image.dtype)

    if image.ndim == 3:
        print("Channels:", image.shape[2])
    else:
        print("Channels: 1")
