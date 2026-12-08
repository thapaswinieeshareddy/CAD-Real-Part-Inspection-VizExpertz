"""JSON-driven CAD/reference versus physical-image inspection utilities.

The mask supplies expected component regions. Image differences are evidence,
not proof of absence: uncertain regions are deliberately marked REVIEW.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def load_mapping(json_path: str | Path, mask_filename: str) -> list[dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if mask_filename in payload:
        parts = payload[mask_filename]
    elif len(payload) == 1:
        parts = next(iter(payload.values()))
    else:
        raise ValueError(f"Could not find mapping for {mask_filename} in {json_path}")
    required = {"Name", "StencilValue"}
    for part in parts:
        if not required.issubset(part):
            raise ValueError("JSON mapping entries must contain Name and StencilValue")
    return parts


def extract_label_plane(mask_bgr: np.ndarray) -> np.ndarray:
    """Dataset's inspected mask stores stencil IDs in the red channel."""
    if mask_bgr.ndim == 2:
        return mask_bgr
    if mask_bgr.ndim == 3 and mask_bgr.shape[2] >= 3:
        return mask_bgr[:, :, 2]
    raise ValueError(f"Unsupported mask shape: {mask_bgr.shape}")


def register_to_reference(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a test-to-reference homography using ORB + RANSAC."""
    if test.shape[:2] != reference.shape[:2]:
        raise ValueError(
            "Test image dimensions differ from the reference. "
            "Automatic resizing is disabled because it can distort inspection."
        )

    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=12000, scaleFactor=1.2, nlevels=8)
    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
    kp_test, des_test = orb.detectAndCompute(test_gray, None)
    if des_ref is None or des_test is None:
        raise RuntimeError("Not enough visual features for image registration")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des_test, des_ref, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        raise RuntimeError(f"Insufficient feature matches: {len(good)}")

    src = np.float32([kp_test[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if homography is None or inlier_mask is None:
        raise RuntimeError("RANSAC could not estimate a reliable transformation")

    inliers = int(inlier_mask.sum())
    ratio = inliers / len(good)
    h, w = reference.shape[:2]
    aligned = cv2.warpPerspective(test, homography, (w, h))
    metrics = {
        "keypoints_reference": len(kp_ref),
        "keypoints_test": len(kp_test),
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio": ratio,
        "homography": homography,
    }
    return aligned, metrics


def component_regions(labels: np.ndarray, parts: list[dict[str, Any]], min_support: int = 500) -> list[dict[str, Any]]:
    """Use the largest connected mask region for each stencil ID.

    Tiny disconnected fragments are commonly mask noise in this dataset.
    Components without sufficient support remain in the report as REVIEW.
    """
    output = []
    for part in parts:
        stencil = int(part["StencilValue"])
        name = str(part["Name"])
        binary = (labels == stencil).astype(np.uint8)
        count, component_map, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if count <= 1:
            output.append({"name": name, "stencil": stencil, "area": 0,
                           "bbox": None, "region": None, "support": "NO_MASK_REGION"})
            continue
        largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = [int(v) for v in stats[largest_idx]]
        component = (component_map == largest_idx).astype(np.uint8)
        support = "OK" if area >= min_support else "LOW_MASK_SUPPORT"
        output.append({"name": name, "stencil": stencil, "area": area,
                       "bbox": (x, y, w, h), "region": component,
                       "support": support})
    return output


def inspect_components(reference: np.ndarray, aligned: np.ndarray,
                       regions: list[dict[str, Any]], change_threshold: int = 30) -> list[dict[str, Any]]:
    """Calculate per-component differences; never infer ABSENT from pixels alone."""
    diff = cv2.absdiff(reference, aligned)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    gray_diff = cv2.GaussianBlur(gray_diff, (5, 5), 0)
    changed = gray_diff > change_threshold
    results = []

    for item in regions:
        base = {
            "component": item["name"],
            "stencil_id": item["stencil"],
            "mask_area": item["area"],
            "changed_pixels": None,
            "changed_percent": None,
            "mean_difference": None,
            "automatic_suggestion": "REVIEW",
            "reason": item["support"],
            "bbox": item["bbox"],
        }
        if item["region"] is None or item["support"] != "OK":
            results.append(base)
            continue

        region = item["region"].astype(bool)
        # Slight dilation includes anti-aliased boundaries without expanding to the full bbox.
        region = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8), 1).astype(bool)
        n = int(region.sum())
        changed_pixels = int(np.count_nonzero(changed & region))
        pct = 100.0 * changed_pixels / max(n, 1)
        mean_diff = float(gray_diff[region].mean())

        # Conservative heuristic: low difference supports presence; larger change is REVIEW.
        # ABSENT must be confirmed by a detector or human reviewer, not this score alone.
        suggestion = "PRESENT" if pct <= 8.0 and mean_diff <= 18.0 else "REVIEW"
        base.update({
            "changed_pixels": changed_pixels,
            "changed_percent": round(pct, 2),
            "mean_difference": round(mean_diff, 2),
            "automatic_suggestion": suggestion,
            "reason": "LOW_DIFFERENCE" if suggestion == "PRESENT" else "VISUAL_CHANGE_REQUIRES_REVIEW",
        })
        results.append(base)
    return results


def make_mask_overlay(reference: np.ndarray, labels: np.ndarray,
                      regions: list[dict[str, Any]]) -> np.ndarray:
    overlay = reference.copy()
    colors = [(int((r["stencil"] * 67) % 256),
               int((r["stencil"] * 131) % 256),
               int((r["stencil"] * 197) % 256)) for r in regions]
    for item, color in zip(regions, colors):
        if item["area"] == 0:
            continue
        mask = labels == item["stencil"]
        tint = np.zeros_like(overlay)
        tint[mask] = color
        overlay[mask] = cv2.addWeighted(overlay[mask], 0.58, tint[mask], 0.42, 0)
    return overlay


def annotate_results(image: np.ndarray, results: list[dict[str, Any]], statuses: dict[int, str]) -> np.ndarray:
    output = image.copy()
    palette = {"PRESENT": (40, 180, 40), "ABSENT": (40, 40, 230), "REVIEW": (0, 190, 255)}
    for row in results:
        bbox = row.get("bbox")
        if bbox is None:
            continue
        x, y, w, h = bbox
        status = statuses.get(row["stencil_id"], row["automatic_suggestion"])
        color = palette.get(status, palette["REVIEW"])
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 5)
        label = f'{row["stencil_id"]}: {row["component"][:28]} [{status}]'
        cv2.putText(output, label, (x, max(25, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return output
