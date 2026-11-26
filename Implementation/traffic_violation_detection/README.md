# AI-Based Traffic Violation Detection System Using Computer Vision and Deep Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-black.svg)](https://flask.palletsprojects.com/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8%20%7C%20Ultralytics-00ffff.svg)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.13-red.svg)](https://opencv.org/)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7-green.svg)](https://github.com/JaidedAI/EasyOCR)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An intelligent, production-ready Computer Vision and Deep Learning capstone platform for automated real-time traffic surveillance, violation detection, vehicle tracking, license plate recognition (ANPR), and evidence capture.

Built as an end-to-end application supporting **both uploaded high-resolution traffic footage and live webcam/CCTV RTSP streams**.

---

## Table of Contents
1. [Problem Statement & Objectives](#problem-statement--objectives)
2. [Traffic Violation Detection Modules](#traffic-violation-detection-modules)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [Project Folder Structure](#project-folder-structure)
6. [Installation & Setup](#installation--setup)
7. [Running the Application](#running-the-application)
8. [Features Walkthrough](#features-walkthrough)
9. [Custom Model Training Pipeline](#custom-model-training-pipeline)
10. [Limitations & Future Enhancements](#limitations--future-enhancements)

---

## Problem Statement & Objectives

Urban traffic management faces critical safety challenges due to widespread non-compliance with traffic regulations:
- **Helmet Non-Compliance** and **Triple Riding** contribute to severe injuries in motorcycle collisions.
- **Red Light Violations** cause fatal intersection collisions.
- **Wrong-Way Driving** poses immediate hazards on divided expressways and one-way corridors.

Manual human policing is labor-intensive, error-prone, and cannot scale to 24/7 intersection coverage. This capstone project engineers an automated computer vision solution to:
- Detect and classify multi-class traffic vehicles (`car`, `motorcycle`, `bus`, `truck`, `person`).
- Maintain persistent tracking trajectories across frames using IoU and centroid association.
- Inspect spatial and temporal vehicle dynamics to identify violations in real time.
- Perform Automatic Number Plate Recognition (ANPR) with EasyOCR.
- Store timestamped violation evidence images in a SQLite database.
- Present traffic intelligence via an interactive analytics dashboard.

---

## Traffic Violation Detection Modules

### 1. Helmet Non-Compliance
- Detects two-wheelers and riding individuals (`person` class).
- Associates riders with their motorcycle based on bounding box intersection and vertical alignment.
- Analyzes rider head region of interest (top 25% ROI) using HSV skin-texture ratios, circular edge curvature, and texture density to identify riders without protective helmets.

### 2. Triple Riding
- Associates multiple detected riders with the underlying motorcycle frame.
- Flags a violation when $\ge 3$ riders are detected on a single two-wheeler.

### 3. Red Light Violation
- Employs a virtual calibration stop line (configurable y-ratio, e.g. 65% of frame height).
- Evaluates the current traffic signal state (`RED`, `YELLOW`, `GREEN`) either via automated color thresholding or manual operator override.
- Automatically captures a violation when a vehicle trajectory crosses the stop line during an active `RED` signal state.
- Employs 10-second deduplication logic to prevent repeatedly charging the same incident.

### 4. Wrong-Way Driving
- Tracks vehicle centroid trajectory vectors $(\Delta x, \Delta y)$ over consecutive frames.
- Compares vehicle heading against the configured permitted direction (`down`, `up`, `left`, `right`).
- Generates a violation when opposing trajectory displacement exceeds tolerance limits.

---

## System Architecture

```
                 +-------------------------------------------------------+
                 |            Input: Video File / Live RTSP / Webcam    |
                 +---------------------------+---------------------------+
                                             |
                                             v
                           +-----------------------------------+
                           |  Frame Preprocessing & Resizing   |
                           +-----------------+-----------------+
                                             |
                                             v
                           +-----------------------------------+
                           |   YOLOv8 Multi-Class Detection    |
                           |   (Vehicles, Two-Wheelers, Persons)|
                           +-----------------+-----------------+
                                             |
                                             v
                           +-----------------------------------+
                           |    Multi-Object Tracker (SORT)    |
                           |  (ID Assignment & Trajectories)   |
                           +-----------------+-----------------+
                                             |
                     +-----------------------+-----------------------+
                     |                       |                       |
                     v                       v                       v
          +--------------------+  +--------------------+  +--------------------+
          | Helmet & Triple    |  | Red Light & Stop   |  | Wrong-Way Movement |
          | Riding Analyzer    |  | Line Check         |  | Vector Analyzer    |
          +----------+---------+  +----------+---------+  +----------+---------+
                     |                       |                       |
                     +-----------------------+-----------------------+
                                             |
                                             v (On Violation)
                           +-----------------------------------+
                           | License Plate Detection & EasyOCR |
                           +-----------------+-----------------+
                                             |
                                             v
                           +-----------------------------------+
                           | Evidence Capture with Metadata    |
                           | Banner & Watermark                |
                           +-----------------+-----------------+
                                             |
                                             v
                           +-----------------------------------+
                           | SQLite Database + Web Dashboard   |
                           +-----------------------------------+
```

---

## Technology Stack

- **Backend Web Framework**: Python 3.10+, Flask 3.1, Flask-CORS
- **Computer Vision & Deep Learning**:
  - `Ultralytics YOLOv8` (Vehicle, Person, and Motorbike detection)
  - `OpenCV` (Preprocessing, Contours, Morphological Filters, Frame Overlay)
  - `EasyOCR` (Optical Character Recognition for License Plate extraction)
  - `PyTorch` & `Torchvision` (Inference execution on CPU / CUDA GPU)
- **Database**: SQLite3 (`traffic_violations.db`)
- **Frontend**:
  - Modern HTML5, CSS3 Custom Properties (Design System)
  - JavaScript (Fetch API, Live Polling, Event Handlers)
  - `Chart.js` (Interactive Doughnut, Bar, and Line charts)
  - `FontAwesome 6` (Professional icons)

---

## Project Folder Structure

```
traffic_violation_detection/
│
├── app.py                     # Flask application entry point and factory
├── requirements.txt           # Python package dependencies
├── config.py                  # Global system configuration and thresholds
│
├── models/                    # Computer Vision and Deep Learning models
│   ├── vehicle_detector.py    # YOLOv8 vehicle & person detector with CV fallback
│   ├── helmet_detector.py     # Rider-motorcycle association & helmet inspection
│   ├── traffic_signal.py      # Traffic light color detector and stop line logic
│   └── license_plate.py       # Plate localization & EasyOCR reader
│
├── detection/                 # Core Detection Engine
│   ├── video_processor.py     # Frame-by-frame file processor & annotator
│   ├── vehicle_tracker.py     # Multi-object tracker (ByteTrack/SORT logic)
│   ├── violation_detector.py  # Rule evaluation engine for 4 violations
│   ├── evidence_capture.py    # Evidence snapshot watermarker & saver
│   └── live_stream.py         # Multipart MJPEG stream manager for CCTV/Webcam
│
├── database/                  # Database Layer
│   ├── db.py                  # SQLite CRUD operations and statistical queries
│   └── schema.sql             # SQL table definitions and default settings
│
├── routes/                    # Flask Blueprint Routes
│   ├── dashboard.py           # Dashboard statistics API & views
│   ├── video.py               # Video upload, processing, and download endpoints
│   ├── live.py                # Webcam / RTSP monitoring controls & stream feed
│   └── violations.py          # Violation management, CSV export, and settings
│
├── templates/                 # Jinja2 HTML5 Templates
│   ├── base.html              # Common responsive layout with navy sidebar
│   ├── dashboard.html         # Analytics KPI cards & Chart.js visualizations
│   ├── video_analysis.html    # Upload, preview, and process traffic footage
│   ├── live_monitoring.html   # Real-time webcam / CCTV surveillance interface
│   ├── violations.html        # Violation log table with filtering and evidence view
│   ├── analytics.html         # Extended analytics charts and vehicle distributions
│   └── settings.html          # Stop line, signal, and confidence calibration
│
├── static/
│   ├── css/style.css          # Clean professional UI design system
│   ├── js/                    # Client-side scripts
│   └── evidence/              # Saved high-res violation evidence images (.jpg)
│
├── uploads/                   # Uploaded traffic video clips (.mp4, .avi)
├── processed_videos/          # Output annotated videos with bounding boxes
└── tests/                     # Test Suite
    ├── test_traffic_system.py # Comprehensive unit & integration tests
    └── generate_sample_video.py # Synthetic traffic footage generator
```

---

## Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Git
- VS Code (Recommended)
- Windows PowerShell or Terminal

### Step 1: Open Terminal and Navigate to Directory
```powershell
cd "C:\Users\EY Ramana\.gemini\antigravity\scratch\traffic_violation_detection"
```

### Step 2: (Optional) Create and Activate a Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies
```powershell
python -m pip install -r requirements.txt
```

---

## Running the Application

### 1. Launch the Server
Execute `app.py`:
```powershell
python app.py
```
Output:
```
=================================================================
AI-Based Traffic Violation Detection System (TrafficAI)
Computer Vision & Deep Learning Capstone Platform
Running at: http://127.0.0.1:5000
=================================================================
```

### 2. Access the Application
Open your browser and navigate to:
[http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## Features Walkthrough

### Module 1: Dashboard
- **Total Vehicles & Violations**: Live aggregates from SQLite database.
- **KPI Cards**: Breakdown of Helmet, Triple Riding, Red Light, and Wrong-Way violations.
- **Chart.js Visualizations**: 7-day temporal trend line and category distribution doughnut chart.
- **Recent Violations Table**: Instant view of the 8 latest infractions.

### Module 2: Video Analysis
- Upload any standard video format (`.mp4`, `.avi`, `.mov`, `.mkv`).
- Live HTML5 video preview prior to processing.
- Tune parameters: Simulated signal state (`RED`, `GREEN`), virtual stop line height (20% to 90%), and direction.
- Real-time progress bar tracking frame-by-frame processing.
- One-click download of the annotated output video.

### Module 3: Live Monitoring
- Start/Stop camera feeds directly from the web interface.
- Supports default Webcam (`0`), external USB cameras (`1`), or custom IP / RTSP CCTV streams (`rtsp://user:pass@ip:port/stream`).
- Real-time counters showing active vehicles in frame and total captured violations.

### Module 4: License Plate Recognition (ANPR)
- Localizes vehicle plate contours using edge and aspect-ratio heuristics.
- Preprocesses plate crops with bilateral noise filtering and adaptive CLAHE contrast enhancement.
- OCR text extraction powered by `EasyOCR`.
- Unclear plates cleanly labeled as `"Number Plate Not Recognized"` to prevent false citations.

### Module 5: Violation Management & CSV Export
- Search records by registration plate or tracking ID.
- Filter by category (`Helmet`, `Triple Riding`, `Red Light`, `Wrong-Way`), status (`Pending`, `Verified`, `Dismissed`), and date.
- Evidence modal preview with high-res timestamped watermark.
- **CSV Export**: Instant download of violation audit sheets for traffic authority records.

---

## Custom Model Training Pipeline

While this project includes a robust YOLOv8 fallback with spatial heuristics, you can train a dedicated YOLOv8 model for Helmet & Number Plate detection:

### 1. Dataset Annotation
Collect images and annotate bounding boxes using [Roboflow](https://roboflow.com/) into YOLO format:
- Class `0`: `helmet`
- Class `1`: `no-helmet`
- Class `2`: `license-plate`

### 2. Train with Ultralytics YOLOv8
```python
from ultralytics import YOLO

# Load base model
model = YOLO('yolov8n.pt')

# Train on custom traffic dataset
model.train(
    data='dataset.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device='0' # or 'cpu'
)

# Export best weights
# Save to: models/custom_helmet_model.pt
```

### 3. Load Trained Model in `config.py`
Set `CUSTOM_HELMET_MODEL = 'models/custom_helmet_model.pt'`.

---

## Testing

Run the automated test suite verifying database operations, tracking consistency, stop line rules, helmet detection, license plate recognition, and Flask endpoints:

```powershell
python -m unittest tests/test_traffic_system.py
```

Generate fresh synthetic traffic evaluation footage:
```powershell
python tests/generate_sample_video.py
```

---

## Limitations & Future Enhancements

### Current Limitations
- High-speed camera motion blur may reduce license plate OCR accuracy in low-light night footage.
- Occlusion in dense bumper-to-bumper traffic may cause temporary ID switching.

### Future Enhancements
- Integration with government vehicle registration databases via REST APIs.
- Automated SMS / Email Challan generation to violators.
- Edge deployment on NVIDIA Jetson Xavier / Orin devices for smart city traffic poles.

---

## License & Credits
Developed as an advanced Computer Vision Capstone Project by senior AI/ML and Computer Vision engineers. Released under the MIT License.
