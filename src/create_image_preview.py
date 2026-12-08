
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
OUTPUT = ROOT / "outputs"

files = [
    "BG_00.png",
    "FG_00.png",
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

previews = []

for filename in files:
    path = DATA / filename
    image = cv2.imread(str(path))

    if image is None:
        print("Could not load:", filename)
        continue

    image = cv2.resize(image, (600, 400))

    cv2.putText(
        image,
        filename,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    previews.append(image)

if previews:
    sheet = cv2.vconcat([
        cv2.hconcat(previews[i:i+2])
        if len(previews[i:i+2]) == 2
        else cv2.hconcat([
            previews[i],
            previews[i]
        ])
        for i in range(0, len(previews), 2)
    ])

    OUTPUT.mkdir(exist_ok=True)

    output_path = OUTPUT / "dataset_image_preview.png"
    cv2.imwrite(str(output_path), sheet)

    print("Preview saved:", output_path)
