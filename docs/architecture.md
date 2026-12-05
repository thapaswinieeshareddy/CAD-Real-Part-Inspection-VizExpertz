# Proposed Architecture: CAD Location and Dimensional Verification

## 1. Objective

The objective of this proposed system is to verify whether physical components in an assembled part are correctly positioned and whether their dimensions match the corresponding CAD design within specified tolerances.

The system combines CAD model information, calibrated camera images, computer vision techniques, and geometric measurements to support automated quality inspection.

It aims to identify:

- Missing or incorrectly placed components.
- Positional deviations from expected CAD locations.
- Dimensional variations from nominal design specifications.
- Components that require further manual inspection.

## 2. High-Level System Architecture

The proposed inspection pipeline consists of the following stages:

```text
       CAD Model and Design Specifications
                       |
                       v
              CAD Feature Extraction
                       |
                       v
              Camera Image Acquisition
                       |
                       v
                Camera Calibration
                       |
                       v
                Image Preprocessing
                       |
                       v
                Component Detection
                       |
                       v
              CAD-to-Image Registration
                       |
                       v
            Position and Dimension Analysis
                       |
                       v
               Tolerance Verification
                       |
                       v
                 Inspection Report
```

### Workflow Description

1. **CAD Feature Extraction:** Extract component geometry, reference points, expected positions, and nominal dimensions from the CAD model.
2. **Image Acquisition:** Capture images of the physical assembly using a controlled camera setup.
3. **Camera Calibration:** Estimate camera parameters and correct lens distortion to improve measurement accuracy.
4. **Image Preprocessing:** Improve image quality through noise reduction, contrast adjustment, and edge detection.
5. **Component Detection:** Identify individual components and their important geometric features.
6. **CAD-to-Image Registration:** Align the CAD reference information with the physical assembly image.
7. **Position and Dimension Analysis:** Calculate component positions and estimate physical dimensions.
8. **Tolerance Verification:** Compare measured values against the permitted design tolerances.
9. **Inspection Report:** Generate a report containing measurements, deviations, and inspection results.

## 3. System Modules

### 3.1 CAD Data Processing

This module extracts the required design information from the CAD model.

**Responsibilities:**

- Import CAD models and assembly information.
- Extract component geometry and dimensions.
- Identify important geometric features such as holes, edges, mounting points, and surfaces.
- Determine expected component positions and orientations.
- Store nominal dimensions and permitted tolerances.

**Output:** Structured CAD reference data containing component identifiers, geometric features, positions, dimensions, and tolerances.

### 3.2 Image Acquisition

This module captures images of the physical assembly.

**Responsibilities:**

- Capture images using a fixed camera setup.
- Maintain consistent camera positioning and lighting conditions.
- Acquire multiple views when a single image is insufficient.
- Ensure that the assembly is visible with adequate image quality.

**Output:** Raw images of the physical assembly.

### 3.3 Camera Calibration

Camera calibration establishes the relationship between image coordinates and the camera's physical imaging system.

**Responsibilities:**

- Calibrate the camera using a known calibration pattern.
- Estimate intrinsic camera parameters.
- Estimate lens distortion coefficients.
- Correct image distortion before geometric measurements.

**Output:** Calibrated camera parameters and corrected images.

### 3.4 Image Preprocessing

This module prepares captured images for component detection and geometric analysis.

**Responsibilities:**

- Convert images into suitable color or grayscale representations.
- Apply noise reduction and filtering.
- Improve contrast and image quality.
- Detect edges and important visual features.

**Output:** Preprocessed images suitable for further analysis.

### 3.5 Component Detection

This module identifies individual physical components in the assembly.

**Responsibilities:**

- Detect components using feature-based computer vision or trained object detection models.
- Identify component boundaries, keypoints, holes, and mounting locations.
- Extract relevant geometric features.
- Associate detected physical components with their corresponding CAD components.

**Possible approaches:**

- Feature-based detection using OpenCV.
- Object detection using models such as YOLO.
- Contour and shape analysis.

**Output:** Detected components with their locations and visual features.

### 3.6 CAD-to-Image Registration

This module aligns the CAD reference information with the captured physical assembly.

**Responsibilities:**

- Match known CAD reference features with features detected in the camera image.
- Estimate the transformation between CAD and image coordinate systems.
- Align the CAD projection with the physical assembly.
- Establish a common reference for positional and dimensional comparison.

**Output:** Registered CAD and real-world image information.

### 3.7 Position Verification

This module evaluates whether each physical component is located correctly.

**Responsibilities:**

- Calculate detected component positions relative to expected CAD positions.
- Measure translation and rotation deviations.
- Compare measured deviations against permitted positional tolerances.
- Identify incorrectly positioned components.

For example, positional deviation can be calculated as:

**Position Error = Measured Position − Expected Position**

For a three-dimensional position:

\[
E_p = \sqrt{(x_m-x_c)^2+(y_m-y_c)^2+(z_m-z_c)^2}
\]

Where:

- \(x_m,y_m,z_m\) represent measured coordinates.
- \(x_c,y_c,z_c\) represent expected CAD coordinates.

**Output:** Component position errors and verification results.

### 3.8 Dimensional Verification

This module checks whether the physical dimensions of components match the CAD specifications.

**Responsibilities:**

- Estimate physical dimensions using calibrated image geometry.
- Use stereo vision or depth sensors when three-dimensional measurements are required.
- Compare measured dimensions with nominal CAD dimensions.
- Calculate dimensional deviations.
- Check whether deviations fall within specified tolerances.

For each dimension:

**Dimensional Deviation = Measured Dimension − Nominal Dimension**

A dimension passes when:

\[
|\text{Deviation}| \leq \text{Allowed Tolerance}
\]

**Output:** Measured dimensions, dimensional deviations, and tolerance verification results.

### 3.9 Decision and Reporting

This module combines the inspection results and generates the final report.

Each component can receive one of the following statuses:

| Status | Description |
|---|---|
| PASS | Position and dimensions are within specified tolerances. |
| FAIL | A verified positional or dimensional tolerance is exceeded. |
| REVIEW | Measurements are uncertain or available image data is insufficient. |

The inspection report can contain:

- Component ID
- Expected position
- Measured position
- Position deviation
- Nominal dimensions
- Measured dimensions
- Dimensional deviations
- Allowed tolerances
- Final inspection status

**Output:** Component-level inspection report in a structured format such as CSV.

## 4. Suggested Technology Stack

| Module | Suggested Technology |
|---|---|
| Programming Language | Python |
| Image Processing | OpenCV |
| Numerical Calculations | NumPy |
| CAD Data Handling | CAD-specific Python libraries |
| Component Detection | YOLO or feature-based detection |
| Camera Calibration | OpenCV |
| 3D Geometry Processing | Open3D |
| Data Handling and Reporting | Pandas |
| User Interface | Streamlit |

## 5. Validation Strategy

The proposed system should be validated using controlled inspection scenarios.

1. **Correct Assembly Testing:** Test the system using correctly assembled physical parts.
2. **Position Deviation Testing:** Introduce known positional deviations and verify whether they are detected.
3. **Dimensional Variation Testing:** Test components with known dimensional variations.
4. **Measurement Accuracy:** Compare calculated measurements with trusted reference measurements.
5. **Tolerance Validation:** Verify whether components are correctly classified according to specified tolerances.
6. **Environmental Testing:** Evaluate performance under different lighting conditions and camera views.

Important evaluation metrics include component detection accuracy, positional measurement error, dimensional measurement error, and tolerance classification accuracy.

## 6. Expected Outcome

The proposed architecture provides a structured approach to automated inspection of physical components against their CAD specifications.

It is designed to verify component presence, placement, and dimensions using computer vision and geometric analysis.

The current working prototype demonstrates image-based region comparison, visual difference analysis, and manual component status confirmation.

The additional modules described in this architecture, including camera calibration, CAD-to-image registration, geometric position verification, and dimensional measurement, represent proposed extensions for a more complete automated inspection system.

## 7. Future Enhancements

- Robust CAD-to-image registration.
- Automatic component detection and classification.
- Three-dimensional position and orientation estimation.
- Calibrated dimensional measurement.
- Automated tolerance verification.
- Improved performance under varying lighting and camera conditions.
- Integration with industrial inspection and quality-control workflows.

---

**Document Type:** Proposed System Architecture  
**Project:** CAD Real-Part Inspection System  
**Author:** Thapaswini Eesha
