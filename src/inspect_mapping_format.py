
import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "sample"

JSON_PATH = DATA_DIR / "0000.json"
MASK_PATH = DATA_DIR / "Mask_00_00.bmp"


def inspect_json():
    print("\n========== JSON INSPECTION ==========")

    with open(JSON_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("JSON type:", type(data).__name__)

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

    print("\nJSON CONTENT:")
    print(json.dumps(data, indent=2)[:5000])


def inspect_mask():
    print("\n========== MASK INSPECTION ==========")

    mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_UNCHANGED)

    if mask is None:
        print("ERROR: Could not load mask:", MASK_PATH)
        return

    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)

    if mask.ndim == 2:
        values, counts = np.unique(mask, return_counts=True)

        print("Number of unique pixel values:", len(values))

        for value, count in zip(values[:100], counts[:100]):
            print(f"Pixel value: {value}, Count: {count}")

    else:
        pixels = mask.reshape(-1, mask.shape[2])
        values, counts = np.unique(
            pixels, axis=0, return_counts=True
        )

        print("Number of unique colors:", len(values))

        for value, count in zip(values[:100], counts[:100]):
            print(f"Pixel color: {value.tolist()}, Count: {count}")


if __name__ == "__main__":
    inspect_json()
    inspect_mask()
