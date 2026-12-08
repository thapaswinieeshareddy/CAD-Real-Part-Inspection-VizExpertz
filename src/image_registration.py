
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs" / "registration"

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(path)

    return image


def register_images(reference, test):
    """
    Align test image to reference using ORB features
    and RANSAC homography estimation.
    """

    if reference.shape != test.shape:
        raise ValueError("Reference and test dimensions must match")

    gray_ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=10000)

    kp_ref, des_ref = orb.detectAndCompute(gray_ref, None)
    kp_test, des_test = orb.detectAndCompute(gray_test, None)

    if des_ref is None or des_test is None:
        raise RuntimeError("Not enough image features")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = matcher.knnMatch(des_test, des_ref, k=2)

    good_matches = []

    for pair in matches:
        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    print("Reference features:", len(kp_ref))
    print("Test features:", len(kp_test))
    print("Good matches:", len(good_matches))

    if len(good_matches) < 10:
        raise RuntimeError("Insufficient matches for registration")

    src_points = np.float32([
        kp_test[m.queryIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    dst_points = np.float32([
        kp_ref[m.trainIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        src_points,
        dst_points,
        cv2.RANSAC,
        4.0
    )

    if homography is None:
        raise RuntimeError("Homography estimation failed")

    inliers = int(inlier_mask.sum())

    print("RANSAC inliers:", inliers)
    print(
        "Inlier ratio:",
        round(inliers / len(good_matches), 3)
    )

    height, width = reference.shape[:2]

    aligned = cv2.warpPerspective(
        test,
        homography,
        (width, height)
    )

    return aligned, homography, inliers, len(good_matches)


def main():
    reference = load_image(DATA / "BG_00.png")

    test_files = [
        "BG_00_TestImage.png",
        "BG_00_TestImage2.png",
        "BG_00_TestImage3.png"
    ]

    for filename in test_files:
        print("\n==========", filename, "==========")

        test = load_image(DATA / filename)

        try:
            aligned, H, inliers, total = register_images(
                reference, test
            )

            diff = cv2.absdiff(reference, aligned)

            gray_diff = cv2.cvtColor(
                diff, cv2.COLOR_BGR2GRAY
            )

            # Suppress small camera and compression variations.
            gray_diff = cv2.GaussianBlur(
                gray_diff, (5, 5), 0
            )

            _, diff_mask = cv2.threshold(
                gray_diff, 30, 255, cv2.THRESH_BINARY
            )

            # Save aligned test image.
            cv2.imwrite(
                str(OUTPUT / f"aligned_{filename}"),
                aligned
            )

            # Save difference visualization.
            cv2.imwrite(
                str(OUTPUT / f"difference_{filename}"),
                diff
            )

            cv2.imwrite(
                str(OUTPUT / f"difference_mask_{filename}"),
                diff_mask
            )

            print("Registration successful")
            print("Saved aligned image and difference maps")

        except Exception as error:
            print("Registration failed:", error)

    print("\nRegistration analysis completed!")


if __name__ == "__main__":
    main()
