\# CAD Real-Part Inspection System



A computer vision-based inspection application that compares CAD reference images with real-world images to identify potentially missing or mismatched components.



The project uses Python, OpenCV, and Streamlit to perform image comparison, visualize differences, review component status, and generate inspection reports.



\## Project Overview



In manufacturing and assembly environments, verifying that all required components are correctly present is important for quality control.



This project explores a computer vision-based approach to real-part inspection by comparing reference images with actual test images.



The application highlights regions with visual differences and provides an interface for reviewing and confirming component status.



\## Key Features



\- \*\*Reference Image Comparison:\*\* Compare real-world test images against a reference image.

\- \*\*Image Processing:\*\* Use OpenCV and NumPy for image processing and comparison.

\- \*\*Region-Based Inspection:\*\* Analyze predefined component regions for visual differences.

\- \*\*Component Status Review:\*\* Review and manually confirm component status as PRESENT, ABSENT, or REVIEW.

\- \*\*Visual Results:\*\* Generate annotated images to highlight inspection regions.

\- \*\*Inspection Reports:\*\* Export inspection results as CSV files.

\- \*\*Interactive Interface:\*\* Use a Streamlit web application to upload images and review results.



\## Technologies Used



| Technology | Purpose |

|---|---|

| Python | Core programming language |

| OpenCV | Image processing and comparison |

| NumPy | Numerical and image array operations |

| Pandas | Inspection report handling |

| Streamlit | Interactive web interface |

| Matplotlib | Visualization |

| Pillow | Image handling |



\## Project Structure



```text

CAD-Real-Part-Inspection/

│

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

│

├── data/

│   └── sample/

│       ├── 0000.json

│       ├── BG\_00.png

│       ├── FG\_00.png

│       ├── Mask\_00\_00.bmp

│       ├── BG\_00\_TestImage.png

│       ├── BG\_00\_TestImage2.png

│       ├── BG\_00\_TestImage3.png

│       └── TestCase2/

│

├── docs/

│   └── architecture.md

│

├── outputs/

│   ├── components/

│   ├── inspection/

│   └── region\_checks/

│

└── src/

&#x20;   ├── analyze\_masks.py

&#x20;   ├── compare\_fastener\_regions.py

&#x20;   ├── compare\_test\_images.py

&#x20;   ├── extract\_components.py

&#x20;   ├── front\_component\_review.py

&#x20;   ├── inspect\_dataset.py

&#x20;   ├── manual\_align.py

&#x20;   ├── register\_images.py

&#x20;   └── visualize\_labels.py

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/thapaswinieeshareddy/CAD-Real-Part-Inspection-VizExpertz.git

cd CAD-Real-Part-Inspection-VizExpertz

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



\### 3. Activate the environment



For Windows:



```bash

venv\\Scripts\\activate

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\## Run the Application



Start the Streamlit application:



```bash

streamlit run app.py

```



Open the local URL displayed in the terminal to access the application.



Upload a test image, review the comparison results, confirm component statuses, and export the inspection report.



\## Inspection Workflow



1\. Load the reference image.

2\. Upload a real-world test image.

3\. Compare the corresponding image regions.

4\. Identify regions with significant visual differences.

5\. Review the detected differences.

6\. Manually confirm the component status.

7\. Generate annotated inspection results and export the CSV report.



\## Results and Outputs



The project includes generated inspection outputs such as:



\- Component extraction images

\- Component boundary visualizations

\- Image registration comparisons

\- Annotated inspection images

\- Region-based difference visualizations

\- CSV component and inspection reports



These outputs are available in the `outputs/` directory.



\## Limitations



The current implementation uses image-based comparison and predefined inspection regions.



Results may be affected by lighting variations, image alignment, camera angle, and other visual changes.



A high difference score indicates a region that requires review; it does not independently prove that a component is missing. Manual verification is supported through the application.



\## Future Enhancements



\- More robust image alignment and registration

\- Automatic component detection using deep learning

\- Geometric verification of component positions

\- Dimension measurement and tolerance checking

\- Improved inspection under different lighting conditions

\- Automated component classification



\## Author



\*\*Thapaswini Eesha\*\*



B.Tech – Computer Science and Engineering



Vellore Institute of Technology



