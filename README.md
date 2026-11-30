# AutoLabel Desktop

**AutoLabel Desktop** is a cross-platform AI-assisted image annotation desktop application built with Python, PySide6, and Ultralytics YOLO. It streamlines dataset preparation by automating object detection, providing real-time bounding box previews, and exporting annotations in standard computer vision formats.

---

## Features

- **AI-Assisted Auto-Labeling:** Run inference using custom or pretrained Ultralytics YOLO (`.pt`) models.
- **Interactive Bounding Box Preview:** Inspect detected objects, confidence scores, and labels directly inside the desktop interface.
- **Multi-Format Export:** Export dataset annotations cleanly (such as YOLO TXT and other supported formats).
- **Multilingual UI:** Switch seamlessly between **English (EN)**, **Portuguese (PT)**, and **Spanish (ES)**.
- **Responsive Architecture:** Multi-threaded inference engine keeps the UI responsive during batch image processing.

---

## Prerequisites

- **Python:** 3.10 or higher
- **Git:** Optional, for cloning the repository
- **Hardware:** CPU or NVIDIA GPU (CUDA-enabled PyTorch recommended for faster batch inference)

---

## Installation & Running from Source

### 1. Clone the Repository

```bash
git clone [https://github.com/PhaellZX/AutoLabelDesktop.git](https://github.com/PhaellZX/AutoLabelDesktop.git)
cd AutoLabelDesktop
```

_(Adjust the repository URL if your remote path differs.)_

### 2. Running on Linux

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install the required dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. Run the application:
```bash
python3 main.py
```

### 3. Running on Windows

1. Create and activate a virtual environment (PowerShell):
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

_(If using Command Prompt / CMD, activate with venv\Scripts\activate.bat instead.)_

2. Install the required dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. Run the application:
```bash
python main.py
```

_(If python3 is mapped on your system, python3 main.py will also work.)_

## Usage Overview

1. Select Working Directories: Choose the input image folder and the output directory where annotations will be saved.
2. Configure Processing Settings: Select your YOLO model file (.pt), target export format, confidence threshold, and preferred UI language.
3. Start Auto-Labeling: Click Start AI Auto-Labeling to process the folder and inspect the generated bounding boxes in the Label Preview panel.

## License

All rights reserved. For commercial binaries or licensing inquiries, please contact the author.