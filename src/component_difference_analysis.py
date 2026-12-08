
import cv2
import csv
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs" / "component_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

REFERENCE_PATH = DATA / "BG_00.png"
MASK_PATH = DATA / "Mask_00_00.bmp"
JSON_PATH = DATA / "0000.json"

TEST_IMAGES = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(path)

    return image


def align_image(reference, test):
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=10000)

    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
    kp_test, des_test = orb.detectAndCompute(test_gray, None)

    if des_ref is None or des_test is None:
        raise RuntimeError("Insufficient image features")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = matcher.knnMatch(des_test, des_ref, k=2)

    good = [
        m for pair in matches
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]

    if len(good) < 10:
        raise RuntimeError("Not enough feature matches")

    src = np.float32([
        kp_test[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        kp_ref[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    H, inliers = cv2.findHomography(
        src, dst, cv2.RANSAC, 4.0
    )

    if H is None:
        raise RuntimeError("Image alignment failed")

    height, width = reference.shape[:2]

    aligned = cv2.warpPerspective(
        test, H, (width, height)
    )

    ratio = float(inliers.sum()) / len(good)

    return aligned, len(good), int(inliers.sum()), ratio


def analyze_component(reference, aligned, labels, item):
    stencil = item["StencilValue"]
    name = item["Name"]

    region = labels == stencil
    pixel_count = int(np.count_nonzero(region))

    if pixel_count == 0:
        return {
            "component": name,
            "stencil_id": stencil,
            "mask_pixels": 0,
            "changed_pixels": 0,
            "changed_percent": 0,
            "mean_difference": 0,
            "diagnostic": "NO_MASK_PIXELS"
        }

    # Pixel-wise image difference
    difference = cv2.absdiff(reference, aligned)

    gray_difference = cv2.cvtColor(
        difference, cv2.COLOR_BGR2GRAY
    )

    gray_difference = cv2.GaussianBlur(
        gray_difference, (5, 5), 0
    )

    changed = gray_difference > 30

    changed_pixels = int(
        np.count_nonzero(changed & region)
    )

    changed_percent = (
        changed_pixels / pixel_count
    ) * 100

    mean_difference = float(
        gray_difference[region].mean()
    )

    if pixel_count < 500:
        diagnostic = "LOW_MASK_SUPPORT"
    else:
        diagnostic = "REVIEW_REQUIRED"

    return {
        "component": name,
        "stencil_id": stencil,
        "mask_pixels": pixel_count,
        "changed_pixels": changed_pixels,
        "changed_percent": round(changed_percent, 2),
        "mean_difference": round(mean_difference, 2),
        "diagnostic": diagnostic
    }


def main():
    print("\n========== COMPONENT DIFFERENCE ANALYSIS ==========")

    reference = load_image(REFERENCE_PATH)

    mask = load_image(MASK_PATH)

    # Stencil values are stored in the red channel.
    labels = mask[:, :, 2]

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)["Mask_00_00.bmp"]

    all_results = []

    for filename in TEST_IMAGES:
        print(f"\nAnalyzing: {filename}")

        test = load_image(DATA / filename)

        aligned, matches, inliers, ratio = align_image(
            reference, test
        )

        print("Good matches:", matches)
        print("RANSAC inliers:", inliers)
        print("Inlier ratio:", round(ratio, 4))

        difference = cv2.absdiff(reference, aligned)

        gray = cv2.cvtColor(
            difference, cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        _, binary = cv2.threshold(
            gray, 30, 255, cv2.THRESH_BINARY
        )

        cv2.imwrite(
            str(OUTPUT / f"difference_{filename}"),
            difference
        )

        cv2.imwrite(
            str(OUTPUT / f"binary_difference_{filename}"),
            binary
        )

        for item in mapping:
            result = analyze_component(
                reference, aligned, labels, item
            )

            result["test_image"] = filename
            all_results.append(result)

            print(
                f"{result['component'][:35]:35} | "
                f"ID={result['stencil_id']:2} | "
                f"Pixels={result['mask_pixels']:8} | "
                f"Changed={result['changed_percent']:6.2f}% | "
                f"{result['diagnostic']}"
            )

    csv_path = OUTPUT / "component_difference_report.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test_image",
                "component",
                "stencil_id",
                "mask_pixels",
                "changed_pixels",
                "changed_percent",
                "mean_difference",
                "diagnostic"
            ]
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\n========================================")
    print("Analysis completed!")
    print("CSV report:", csv_path)


if __name__ == "__main__":
    main()
