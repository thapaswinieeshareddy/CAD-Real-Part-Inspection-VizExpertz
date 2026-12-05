
import os
import json
import cv2
import numpy as np

ROOT = "data/sample"

def inspect_dataset():
    print("\n========== DATASET INSPECTION ==========\n")

    for current, folders, files in os.walk(ROOT):
        for file in files:
            path = os.path.join(current, file)

            if file.endswith(".json"):
                with open(path, "r") as f:
                    data = json.load(f)

                print("\nJSON:", file)

                for key, parts in data.items():
                    print("Mapping:", key)
                    print("Total mapped parts:", len(parts))

                    for part in parts:
                        print(
                            part["StencilValue"],
                            "->",
                            part["Name"]
                        )

            elif file.lower().endswith(
                (".png", ".bmp", ".jpeg", ".jpg")
            ):
                image = cv2.imread(
                    path,
                    cv2.IMREAD_UNCHANGED
                )

                if image is None:
                    print("Could not load:", path)
                    continue

                print(
                    "\nIMAGE:", file,
                    "| Shape:", image.shape,
                    "| Type:", image.dtype
                )

                if "Mask" in file:
                    mask = image[:, :, 2] if image.ndim == 3 else image
                    values, counts = np.unique(
                        mask, return_counts=True
                    )

                    print("Unique mask values:", len(values))
                    print("Pixel mapping:")

                    for value, count in zip(values, counts):
                        print(f"Value {value}: {count} pixels")

if __name__ == "__main__":
    inspect_dataset()
