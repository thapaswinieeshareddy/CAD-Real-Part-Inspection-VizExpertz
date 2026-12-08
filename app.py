from pathlib import Path
from io import BytesIO
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from inspection_engine import (  # noqa: E402
    read_bgr, load_mapping, extract_label_plane, register_to_reference,
    component_regions, inspect_components, make_mask_overlay, annotate_results,
)

st.set_page_config(page_title="CAD Real-Part Inspection", page_icon="🔍", layout="wide")
st.title("🔍 CAD Real-Part Inspection System")
st.caption("Problem Statement 1 — JSON-driven component presence inspection")

DATA_DIR = PROJECT_DIR / "data" / "sample"
REFERENCE_PATH = DATA_DIR / "BG_00.png"
CAD_PATH = DATA_DIR / "FG_00.png"
MASK_PATH = DATA_DIR / "Mask_00_00.bmp"
JSON_PATH = DATA_DIR / "0000.json"

missing = [p.name for p in (REFERENCE_PATH, MASK_PATH, JSON_PATH) if not p.exists()]
if missing:
    st.error("Required dataset files are missing: " + ", ".join(missing))
    st.info("Keep BG_00.png, Mask_00_00.bmp and 0000.json in data/sample/.")
    st.stop()

try:
    reference = read_bgr(REFERENCE_PATH)
    mask_bgr = read_bgr(MASK_PATH)
    labels = extract_label_plane(mask_bgr)
    parts = load_mapping(JSON_PATH, MASK_PATH.name)
except Exception as exc:
    st.exception(exc)
    st.stop()

if reference.shape[:2] != labels.shape[:2]:
    st.error(f"Reference/mask size mismatch: {reference.shape[:2]} vs {labels.shape[:2]}")
    st.stop()

regions = component_regions(labels, parts)
mask_overlay = make_mask_overlay(reference, labels, regions)
cad_image = read_bgr(CAD_PATH) if CAD_PATH.exists() else None
cad_overlay = None
if cad_image is not None and cad_image.shape[:2] == labels.shape[:2]:
    cad_overlay = make_mask_overlay(cad_image, labels, regions)

st.subheader("1. Select a physical inspection image")
known_tests = sorted(DATA_DIR.glob("BG_00_TestImage*.png"))
choice = st.selectbox("Dataset test image", ["Upload another image"] + [p.name for p in known_tests])
upload = None
if choice == "Upload another image":
    upload = st.file_uploader("Upload physical image", type=["png", "jpg", "jpeg", "bmp"])
    if upload is None:
        st.info("Choose one of the bundled test images or upload a physical image.")
        st.stop()
    test = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
else:
    test = read_bgr(DATA_DIR / choice)

if test is None:
    st.error("Could not decode the selected image.")
    st.stop()
if test.shape[:2] != reference.shape[:2]:
    st.error(f"Image dimensions differ. Reference: {reference.shape[1]}×{reference.shape[0]}, test: {test.shape[1]}×{test.shape[0]}. No resizing was applied.")
    st.stop()

st.subheader("2. CAD/reference and physical image")
if cad_overlay is not None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(cv2.cvtColor(cad_overlay, cv2.COLOR_BGR2RGB), caption="FG_00 CAD/render image with mask labels", use_container_width=True)
    with c2:
        st.image(cv2.cvtColor(mask_overlay, cv2.COLOR_BGR2RGB), caption="BG_00 physical reference with mask labels", use_container_width=True)
    with c3:
        st.image(cv2.cvtColor(test, cv2.COLOR_BGR2RGB), caption="Selected physical test image", use_container_width=True)
else:
    c1, c2 = st.columns(2)
    with c1:
        st.image(cv2.cvtColor(mask_overlay, cv2.COLOR_BGR2RGB), caption="Physical reference with JSON mask labels", use_container_width=True)
    with c2:
        st.image(cv2.cvtColor(test, cv2.COLOR_BGR2RGB), caption="Selected physical test image", use_container_width=True)

st.subheader("3. Registration and component analysis")
try:
    aligned, reg = register_to_reference(reference, test)
    results = inspect_components(reference, aligned, regions)
except Exception as exc:
    st.error(f"Inspection could not be completed: {exc}")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Good feature matches", reg["good_matches"])
m2.metric("RANSAC inliers", reg["inliers"])
m3.metric("Inlier ratio", f'{reg["inlier_ratio"]:.1%}')
if reg["inlier_ratio"] < 0.35 or reg["inliers"] < 30:
    st.warning("Registration confidence is low. Treat component comparisons as REVIEW.")
    for row in results:
        row["automatic_suggestion"] = "REVIEW"
        row["reason"] = "LOW_REGISTRATION_CONFIDENCE"

st.caption("Low image difference suggests a component is present. Significant difference is REVIEW, not automatic proof of absence. Components without reliable mask support also require review.")

st.subheader("4. Review component statuses")
st.write(f"Loaded {len(parts)} JSON components. Set ABSENT only after checking the physical crop.")
statuses = {}
for row in results:
    sid = row["stencil_id"]
    suggested = row["automatic_suggestion"]
    default_index = ["PRESENT", "ABSENT", "REVIEW"].index(suggested)
    with st.expander(f'{sid:02d} — {row["component"]} | Suggested: {suggested} | {row["reason"]}'):
        if row["bbox"] is not None:
            x, y, w, h = row["bbox"]
            pad = max(25, int(max(w, h) * 0.20))
            x1, y1 = max(0, x-pad), max(0, y-pad)
            x2, y2 = min(aligned.shape[1], x+w+pad), min(aligned.shape[0], y+h+pad)
            crop = aligned[y1:y2, x1:x2]
            st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption="Aligned physical component region", width=420)
        else:
            st.warning("This stencil ID has no pixels in the mask. The component cannot be spatially inspected from this mask.")
        if row["changed_percent"] is not None:
            st.write(f'Changed pixels: {row["changed_percent"]:.2f}% | Mean difference: {row["mean_difference"]:.2f}')
        statuses[sid] = st.selectbox("Verified status", ["PRESENT", "ABSENT", "REVIEW"], index=default_index, key=f"status_{sid}")

final_image = annotate_results(aligned, results, statuses)
rows_for_csv = []
for row in results:
    rows_for_csv.append({
        "stencil_id": row["stencil_id"], "component": row["component"],
        "mask_area": row["mask_area"], "changed_pixels": row["changed_pixels"],
        "changed_percent": row["changed_percent"], "mean_difference": row["mean_difference"],
        "automatic_suggestion": row["automatic_suggestion"],
        "verified_status": statuses.get(row["stencil_id"], "REVIEW"), "reason": row["reason"]
    })
df = pd.DataFrame(rows_for_csv)

st.subheader("5. Inspection summary")
present = sum(v == "PRESENT" for v in statuses.values())
absent = sum(v == "ABSENT" for v in statuses.values())
review = sum(v == "REVIEW" for v in statuses.values())
a, b, c, d = st.columns(4)
a.metric("Expected components", len(parts))
b.metric("Present", present)
c.metric("Absent", absent)
d.metric("Needs review", review)
st.dataframe(df, use_container_width=True, hide_index=True)

st.subheader("6. Highlighted inspection output")
st.image(cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB), use_container_width=True)

csv_bytes = df.to_csv(index=False).encode("utf-8")
_, png_bytes = cv2.imencode(".png", final_image)
d1, d2 = st.columns(2)
with d1:
    st.download_button("Download component report (CSV)", csv_bytes, "component_inspection_report.csv", "text/csv", use_container_width=True)
with d2:
    st.download_button("Download highlighted image (PNG)", png_bytes.tobytes(), "inspection_highlighted.png", "image/png", use_container_width=True)

st.warning("This version analyzes all JSON entries, but image-difference suggestions are conservative. ABSENT is a human-verified status; mask IDs with no usable region and components with fragmented masks require review. Do not present this as fully autonomous detection until validated against labeled examples.")
