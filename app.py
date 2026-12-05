
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from io import BytesIO

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="CAD Real-Part Inspection",
    page_icon="🔍",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = PROJECT_DIR / "data" / "sample" / "BG_00.png"

# Approximate fastener centres on the 3024 x 4032 reference image.
REGIONS = {
    "Top-left": (1545, 1050),
    "Top-right": (2820, 1030),
    "Centre": (2180, 1570),
    "Bottom-left": (1660, 2045),
    "Bottom-right": (2685, 2000),
}

ROI_SIZE = 320

# ---------------- IMAGE FUNCTIONS ----------------

def load_image(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return np.array(image)


def compare_region(reference, test, center):
    x, y = center
    half = ROI_SIZE // 2

    x1, x2 = max(0, x - half), min(reference.shape[1], x + half)
    y1, y2 = max(0, y - half), min(reference.shape[0], y + half)

    ref_roi = reference[y1:y2, x1:x2]
    test_roi = test[y1:y2, x1:x2]

    if ref_roi.size == 0 or test_roi.size == 0:
        return None, None

    if ref_roi.shape != test_roi.shape:
        test_roi = cv2.resize(
            test_roi,
            (ref_roi.shape[1], ref_roi.shape[0])
        )

    difference = cv2.absdiff(ref_roi, test_roi)
    score = float(np.mean(difference))
    changed_fraction = float(np.mean(
        np.max(difference, axis=2) > 25
    ))

    return score, changed_fraction


def annotate_image(image, results):
    output = image.copy()

    for item in results:
        x, y = item["Center"]
        half = ROI_SIZE // 2

        x1, y1 = x - half, y - half
        x2, y2 = x + half, y + half

        status = item["Final status"]

        if status == "PRESENT":
            color = (0, 180, 0)
        elif status == "ABSENT":
            color = (220, 0, 0)
        else:
            color = (255, 165, 0)

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 8)
        cv2.putText(
            output,
            f'{item["Component"]}: {status}',
            (x1, max(45, y1 - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            3
        )

    return output


# ---------------- APPLICATION ----------------

st.title("🔍 CAD Real-Part Inspection System")

st.write(
    "Upload a real test image to compare selected component regions "
    "against the reference assembly image."
)

if not REFERENCE_PATH.exists():
    st.error(f"Reference image not found: {REFERENCE_PATH}")
    st.stop()

reference = load_image(REFERENCE_PATH.read_bytes())

st.subheader("1. Upload test image")

uploaded_file = st.file_uploader(
    "Choose a test image",
    type=["png", "jpg", "jpeg", "bmp"]
)

if uploaded_file is None:
    st.info("Upload a test image to begin inspection.")
    st.image(reference, caption="Reference assembly image", width=500)
    st.stop()

test_image = load_image(uploaded_file.getvalue())

if test_image.shape != reference.shape:
    st.warning(
        "The uploaded image has different dimensions. "
        "It will be resized to the reference dimensions for this prototype."
    )
    test_image = cv2.resize(
        test_image,
        (reference.shape[1], reference.shape[0])
    )

st.subheader("2. Image comparison")

col1, col2 = st.columns(2)

with col1:
    st.image(reference, caption="Reference image", use_container_width=True)

with col2:
    st.image(test_image, caption="Uploaded test image", use_container_width=True)

# ---------------- ANALYSIS ----------------

st.subheader("3. Component inspection")

st.caption(
    "A low difference score means the region resembles the reference. "
    "A high score indicates a change and requires review; it does not "
    "automatically prove that a component is absent."
)

threshold = st.slider(
    "Difference threshold for flagging a region for review",
    min_value=1.0,
    max_value=50.0,
    value=10.0,
    step=1.0
)

results = []

for component, center in REGIONS.items():
    score, changed_fraction = compare_region(
        reference, test_image, center
    )

    if score is None:
        suggested = "REVIEW"
        score = 0.0
        changed_fraction = 0.0
    elif score > threshold:
        suggested = "REVIEW"
    else:
        suggested = "PRESENT"

    results.append({
        "Component": component,
        "Center": center,
        "Difference score": round(score, 3),
        "Changed pixel fraction": round(changed_fraction, 3),
        "Automatic suggestion": suggested,
        "Final status": suggested
    })

# ---------------- MANUAL REVIEW ----------------

st.subheader("4. Confirm component status")

st.write(
    "Review each component below. You can change the final status "
    "after visually checking the uploaded image."
)

for item in results:
    with st.expander(
        f'{item["Component"]} — Suggested: {item["Automatic suggestion"]}'
    ):
        x, y = item["Center"]
        half = ROI_SIZE // 2

        crop = test_image[
            max(0, y-half):min(test_image.shape[0], y+half),
            max(0, x-half):min(test_image.shape[1], x+half)
        ]

        st.image(crop, caption=f'{item["Component"]} inspection region')

        st.write(f'Difference score: {item["Difference score"]}')
        st.write(
            f'Changed pixel fraction: '
            f'{item["Changed pixel fraction"]:.1%}'
        )

        item["Final status"] = st.selectbox(
            f'Final status for {item["Component"]}',
            ["PRESENT", "ABSENT", "REVIEW"],
            index=["PRESENT", "ABSENT", "REVIEW"].index(
                item["Final status"]
            ),
            key=f'status_{item["Component"]}'
        )

# ---------------- RESULTS ----------------

st.subheader("5. Inspection results")

results_df = pd.DataFrame([
    {
        "Component": item["Component"],
        "Difference score": item["Difference score"],
        "Changed pixel fraction": item["Changed pixel fraction"],
        "Automatic suggestion": item["Automatic suggestion"],
        "Final status": item["Final status"]
    }
    for item in results
])

st.dataframe(results_df, use_container_width=True, hide_index=True)

present_count = sum(r["Final status"] == "PRESENT" for r in results)
absent_count = sum(r["Final status"] == "ABSENT" for r in results)
review_count = sum(r["Final status"] == "REVIEW" for r in results)

c1, c2, c3 = st.columns(3)
c1.metric("Present", present_count)
c2.metric("Absent", absent_count)
c3.metric("Needs review", review_count)

annotated = annotate_image(test_image, results)

st.subheader("6. Inspection visualization")
st.image(
    annotated,
    caption="Uploaded image with component inspection regions and final statuses",
    use_container_width=True
)

csv_data = results_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download inspection report (CSV)",
    data=csv_data,
    file_name="inspection_report.csv",
    mime="text/csv"
)

st.success("Inspection completed. Review the results before using them.")

st.caption(
    "Prototype limitation: fixed inspection regions and pixel differences "
    "are sensitive to lighting, alignment, camera angle and appearance "
    "changes. Final statuses should be visually verified. This prototype "
    "does not yet perform calibrated CAD-to-image dimensional inspection."
)
