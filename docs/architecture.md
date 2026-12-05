

\# Proposed Architecture: CAD Location and Dimensional Verification



\## 1. Objective



The objective is to verify whether each physical component is positioned correctly and whether its dimensions match the corresponding CAD design within specified tolerances.



The proposed system uses calibrated camera images, CAD model data, computer vision, and geometric measurements.



\## 2. High-Level Workflow



```text

CAD Model and Design Specifications

&#x20;                |

&#x20;                v

&#x20;      CAD Feature Extraction

&#x20;                |

&#x20;                v

&#x20;      Camera Image Acquisition

&#x20;                |

&#x20;                v

&#x20;         Camera Calibration

&#x20;                |

&#x20;                v

&#x20;      Image Preprocessing

&#x20;                |

&#x20;                v

&#x20;      Component Detection

&#x20;                |

&#x20;                v

&#x20;      CAD-to-Image Registration

&#x20;                |

&#x20;                v

&#x20;    Position and Dimension Analysis

&#x20;                |

&#x20;                v

&#x20;      Tolerance Verification

&#x20;                |

&#x20;                v

&#x20;         Inspection Report

```



\## 3. Main Modules



\### A. CAD Data Processing



\- Import the CAD model and assembly information.

\- Extract component geometry, dimensions, reference points, and expected positions.

\- Identify important geometric features such as holes, edges, mounting points, and surfaces.

\- Store nominal dimensions and permitted tolerances.



\### B. Image Acquisition



\- Capture images of the physical assembly using a fixed camera setup.

\- Maintain consistent lighting and camera positioning.

\- Capture multiple views when a single image cannot show all required dimensions.



\### C. Camera Calibration



\- Calibrate the camera using a known calibration pattern.

\- Estimate camera intrinsic parameters and lens distortion.

\- Correct image distortion before performing geometric measurements.



\### D. Image Preprocessing



\- Convert images into a suitable color or grayscale representation.

\- Apply noise reduction and contrast adjustment.

\- Detect edges and important visual features.



\### E. Component Detection



\- Detect individual components using feature-based computer vision or a trained object detection model.

\- Identify component boundaries, keypoints, holes, and mounting locations.

\- Associate detected physical components with their corresponding CAD components.



\### F. CAD-to-Image Registration



\- Match known CAD reference features with features detected in the camera image.

\- Estimate the relative pose between the CAD coordinate system and the camera.

\- Use geometric transformations to align the CAD projection with the physical assembly.



\### G. Position Verification



\- Calculate the detected component position relative to its expected CAD position.

\- Measure translation and rotation errors.

\- Compare the calculated errors with the permitted positional tolerances.



\### H. Dimensional Verification



\- Estimate physical dimensions using calibrated image geometry.

\- Use stereo vision or depth sensors when three-dimensional measurements are required.

\- Compare measured dimensions with nominal CAD dimensions.

\- Calculate dimensional deviations.



For each dimension:



Deviation = Measured Dimension - Nominal Dimension



A dimension passes when:



Absolute(Deviation) <= Allowed Tolerance



\### I. Decision and Reporting



Each inspected component can receive a result:



\- PASS: Position and dimensions are within tolerance.

\- FAIL: A verified position or dimensional tolerance is exceeded.

\- REVIEW: The measurement is uncertain or insufficient image data is available.



Generate a report containing component ID, expected position, measured position, nominal dimensions, measured dimensions, deviations, tolerances, and final status.



\## 4. Suggested Technology Stack



| Module | Suggested Technology |

|---|---|

| Image processing | OpenCV |

| Numerical calculations | NumPy |

| CAD data handling | CAD-specific Python libraries |

| Component detection | YOLO or feature-based detection |

| Camera calibration | OpenCV |

| 3D geometry | Open3D |

| Reporting | Pandas |

| User interface | Streamlit |



\## 5. Validation Strategy



\- Test the system with correctly assembled parts.

\- Introduce known positional deviations.

\- Test parts with known dimensional variations.

\- Compare measured values against reference measurements.

\- Evaluate detection accuracy and measurement error.

\- Validate the system across different lighting conditions and camera views.



\## 6. Expected Outcome



The proposed architecture provides a path toward automated inspection of component presence, placement, and dimensions. The working prototype currently demonstrates image-based region comparison and manual status confirmation. Full geometric and dimensional verification would require the additional calibration, registration, and measurement modules described above.



