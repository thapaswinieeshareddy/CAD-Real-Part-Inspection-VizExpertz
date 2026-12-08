
import json
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

with open(DATA / "0000.json", "r", encoding="utf-8") as f:
    mapping = json.load(f)["Mask_00_00.bmp"]

mask = cv2.imread(
    str(DATA / "Mask_00_00.bmp"),
    cv2.IMREAD_COLOR
)

labels = mask[:, :, 2]

print("\n========== CLEAN COMPONENT ANALYSIS ==========")

report = []

for item in mapping:
    name = item["Name"]
    stencil = item["StencilValue"]

    binary = (labels == stencil).astype(np.uint8)

    count, component_labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    )

    regions = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        regions.append({
            "area": int(area),
            "bbox": [int(x), int(y), int(w), int(h)]
        })

    regions.sort(key=lambda r: r["area"], reverse=True)

    meaningful = [
        region for region in regions
        if region["area"] >= 50
    ]

    largest = regions[0]["area"] if regions else 0

    report.append({
        "name": name,
        "stencil_value": stencil,
        "total_regions": len(regions),
        "regions_over_50_pixels": len(meaningful),
        "largest_region": largest,
        "regions": meaningful[:10]
    })

    print(f"\n{name} (ID={stencil})")
    print("Total regions:", len(regions))
    print("Regions >= 50 pixels:", len(meaningful))
    print("Largest region:", largest)

    for region in meaningful[:5]:
        print(
            "  Area:", region["area"],
            "BBox:", region["bbox"]
        )

report_path = OUTPUT / "clean_component_report.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nReport saved:", report_path)
