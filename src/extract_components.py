
import os
import json
import cv2
import numpy as np
import pandas as pd

DATA_DIR = "data/sample"
OUTPUT_DIR = "outputs/components"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_components(json_path, mask_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mask_image = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

    if mask_image is None:
        raise ValueError(f"Cannot load mask: {mask_path}")

    # OpenCV uses BGR ordering. Red channel stores labels.
    labels = (
        mask_image[:, :, 2]
        if mask_image.ndim == 3
        else mask_image
    )

    # Get component mapping
    parts = next(iter(data.values()))

    case_name = os.path.basename(os.path.dirname(json_path))
    if not case_name:
        case_name = "main_dataset"

    case_output = os.path.join(OUTPUT_DIR, case_name)
    os.makedirs(case_output, exist_ok=True)

    overlay = cv2.cvtColor(labels, cv2.COLOR_GRAY2BGR)
    overlay[:] = 0

    results = []

    for part in parts:
        value = int(part["StencilValue"])
        name = part["Name"]

        binary_mask = (labels == value).astype(np.uint8) * 255

        area = int(np.count_nonzero(binary_mask))

        points = cv2.findNonZero(binary_mask)

        if points is not None:
            x, y, w, h = cv2.boundingRect(points)
            status = "PRESENT_IN_CAD_MASK"

            # Deterministic color for each component
            color = (
                int((value * 67) % 256),
                int((value * 131) % 256),
                int((value * 197) % 256)
            )

            overlay[binary_mask > 0] = color

            cv2.imwrite(
                os.path.join(
                    case_output,
                    f"{value:02d}_{name.replace(' ', '_')}.png"
                ),
                binary_mask
            )
        else:
            x = y = w = h = 0
            status = "NOT_REPRESENTED_IN_MASK"

        results.append({
            "stencil_value": value,
            "part_name": name,
            "pixel_area": area,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "status": status
        })

    # Save visualized component labels
    cv2.imwrite(
        os.path.join(case_output, "component_overlay.png"),
        overlay
    )

    # Save component report
    report = pd.DataFrame(results)

    report.to_csv(
        os.path.join(case_output, "component_report.csv"),
        index=False
    )

    print(f"\nDataset: {case_name}")
    print("Total mapped parts:", len(results))
    print("Represented in mask:",
          sum(r["pixel_area"] > 0 for r in results))
    print("Not represented in mask:",
          sum(r["pixel_area"] == 0 for r in results))
    print("Output:", case_output)


def main():
    for root, dirs, files in os.walk(DATA_DIR):
        json_files = [
            f for f in files if f.endswith(".json")
        ]

        mask_files = [
            f for f in files
            if f.lower().endswith(".bmp")
            and "mask" in f.lower()
        ]

        for json_file in json_files:
            if not mask_files:
                print("No mask found beside:", json_file)
                continue

            json_path = os.path.join(root, json_file)
            mask_path = os.path.join(root, mask_files[0])

            extract_components(json_path, mask_path)


if __name__ == "__main__":
    main()
