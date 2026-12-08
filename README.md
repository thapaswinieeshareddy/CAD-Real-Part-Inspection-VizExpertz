# CAD Real-Part Inspection System

A computer-vision-based application for inspecting physical components against CAD/reference images using image registration, component masks, and image-difference analysis.

The project provides an interactive Streamlit dashboard to visualize component information, compare reference and physical images, review inspection results, and generate downloadable reports.

## 1. Problem Statement

The objective is to develop a system that identifies and inspects components in physical assembly images using the corresponding CAD/reference images, segmentation masks, and JSON component metadata.

The system aims to:

- Identify components listed in the provided JSON file.
- Compare physical assembly images with CAD/reference images.
- Analyze component-level visual differences.
- Highlight regions that may require inspection.
- Present component-wise inspection results.
- Support future position and dimensional verification.

## 2. Features Implemented

### Image Processing and Registration
- Loads CAD/reference images and physical test images.
- Uses feature-based image registration to align images.
- Uses ORB feature detection and matching with homography-based alignment.
- Displays registration matches and alignment information.

### Component Mapping and Analysis
- Reads component names and stencil values from JSON metadata.
- Uses segmentation masks to identify component regions.
- Performs component-level image-difference analysis.
- Generates visual overlays and component inspection images.
- Identifies regions with significant visual differences for further review.

### Inspection Dashboard
- Interactive Streamlit interface.
- Reference and physical image visualization.
- Component-wise inspection information.
- Inspection status classification:
  - PRESENT
  - ABSENT
  - REVIEW REQUIRED
- Summary of inspection results.
- Annotated inspection visualizations.

### Report Generation
- CSV inspection reports.
- Annotated PNG images.
- Component analysis reports.
- Downloadable inspection results.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Streamlit | Interactive web dashboard |
| OpenCV | Image processing and registration |
| NumPy | Numerical operations and image arrays |
| Pandas | Component analysis and CSV reports |
| JSON | Component metadata and mapping |
| Matplotlib | Image visualization |

## 4. Project Structure

```text
CAD-Real-Part-Inspection-VizExpertz/
│
├── app.py
│
├── data/
│   └── sample/
│       ├── 0000.json
│       ├── BG_00.png
│       ├── FG_00.png
│       ├── BG_00_TestImage.png
│       ├── BG_00_TestImage2.png
│       ├── BG_00_TestImage3.png
│       └── Mask_00_00.bmp
│
├── docs/
│   └── architecture.md
│
├── outputs/
│   ├── components/
│   ├── inspection/
│   ├── registration/
│   ├── component_analysis/
│   ├── assembly_inspection/
│   ├── mask_overlays/
│   └── suspicious_components/
│
├── src/
│   ├── inspection_engine.py
│   ├── image_registration.py
│   ├── component_difference_analysis.py
│   ├── fastener_assembly_inspector.py
│   ├── assembly_classifier.py
│   ├── analyze_masks.py
│   ├── extract_components.py
│   ├── inspect_dataset.py
│   └── other analysis and visualization scripts
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Installation and Setup

### Prerequisites

- Python 3.11 or later
- Git
- pip

### Step 1: Clone the repository

```bash
git clone https://github.com/thapaswinieeshareddy/CAD-Real-Part-Inspection-VizExpertz.git
```

### Step 2: Navigate into the project

```bash
cd CAD-Real-Part-Inspection-VizExpertz
```

### Step 3: Create a virtual environment

Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

## 6. Running the Application

Start the Streamlit application using:

```bash
python -m streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 7. Inspection Workflow

The application follows this general workflow:

1. Load the reference/CAD-related image and physical test image.
2. Read component metadata from the JSON file.
3. Load segmentation masks and map stencil values to components.
4. Detect image features and perform image registration.
5. Compare aligned reference and physical image regions.
6. Calculate component-level image differences.
7. Generate inspection status suggestions.
8. Display component analysis and annotated visualizations.
9. Export inspection reports in CSV and PNG formats.

## 8. Proposed Architecture – Position and Dimensional Verification

The project also includes an architecture document describing a possible extension for more comprehensive physical-part verification.

The proposed approach includes:

- CAD model and design specification extraction.
- Camera calibration and image preprocessing.
- Geometric alignment between CAD and physical images.
- Component localization and segmentation.
- Position and orientation comparison.
- Dimensional measurement and tolerance evaluation.
- Inspection reporting and visualization.

Refer to `docs/architecture.md` for the detailed architecture.

## 9. Limitations and Future Improvements

The current implementation uses image registration, segmentation masks, image-difference analysis, and rule-based inspection suggestions.

Some component results require human verification. Image differences can also be affected by lighting, shadows, orientation, and alignment errors.

Future improvements include:

- More robust automatic component detection.
- Improved missing-component classification.
- Better handling of overlapping and partially visible components.
- Camera calibration and accurate dimensional measurement.
- Automated position and orientation tolerance checks.
- More comprehensive validation across different assemblies.

The proposed dimensional-verification architecture is a future extension and should not be confused with fully implemented dimensional measurement.

## 10. Expected Outcome

The application provides an interactive environment for comparing physical assembly images with CAD/reference information, analyzing component-level differences, reviewing potentially missing or misplaced components, and generating inspection reports.

It establishes a foundation for extending the workflow into a more comprehensive automated CAD-based quality inspection system.

---

**Repository:** https://github.com/thapaswinieeshareddy/CAD-Real-Part-Inspection-VizExpertz
