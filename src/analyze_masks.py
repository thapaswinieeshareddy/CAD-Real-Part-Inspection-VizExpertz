
import os
import cv2
import numpy as np

ROOT = "data/sample"
OUTPUT = "outputs"

os.makedirs(OUTPUT, exist_ok=True)

def analyze_masks():
    print("\n========== MASK ANALYSIS ==========\n")

    for current, folders, files in os.walk(ROOT):

        for file in files:
            if not file.lower().endswith(".bmp"):
                continue

            if "mask" not in file.lower():
                continue

            path = os.path.join(current, file)

            mask = cv2.imread(
                path,
                cv2.IMREAD_UNCHANGED
            )

            if mask is None:
                print("Failed to load:", path)
                continue

            print("\nFile:", path)
            print("Shape:", mask.shape)

            if mask.ndim == 2:
                channels = {"Grayscale": mask}
            else:
                channels = {
                    "Blue": mask[:, :, 0],
                    "Green": mask[:, :, 1],
                    "Red": mask[:, :, 2]
                }

            for name, channel in channels.items():
                values, counts = np.unique(
                    channel,
                    return_counts=True
                )

                print(
                    f"\n{name} channel:"
                    f"\nUnique values: {len(values)}"
                    f"\nFirst values: {values[:40]}"
                )

            # Save a preview of the red channel
            red = mask if mask.ndim == 2 else mask[:, :, 2]

            preview = cv2.applyColorMap(
                cv2.normalize(
                    red,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX
                ),
                cv2.COLORMAP_JET
            )

            output_name = os.path.splitext(file)[0] + "_preview.png"

            cv2.imwrite(
                os.path.join(OUTPUT, output_name),
                preview
            )

            print("\nPreview saved:", output_name)

if __name__ == "__main__":
    analyze_masks()
