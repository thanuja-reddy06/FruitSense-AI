# 🍎 FruitSense AI

### Intelligent Fruit Ripeness Detection Using Dual Deep Learning Models

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-blue)
![Flask](https://img.shields.io/badge/Flask-Backend-black)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Status](https://img.shields.io/badge/Status-Working%20Prototype-brightgreen)

## Overview

FruitSense AI is a computer vision-based web application that identifies fruits and predicts their ripeness stages using a dual-model deep learning architecture.

The system combines YOLOv8 object detection with a dedicated fruit classification model to support image-based and live camera analysis.

## Features

- Image upload and drag-and-drop support
- Live camera detection
- Multiple fruit detection
- Bounding box visualization
- Fruit and ripeness confidence scores
- Ripeness-based recommendations
- Prediction history
- Downloadable analysis reports
- Dark and light themes
- Interactive web dashboard

## Supported Fruits

| Fruit | Unripe | Ripe | Overripe |
|---|---|---|---|
| Apple | Supported | Supported | Supported |
| Banana | Supported | Supported | Supported |
| Mango | Supported | Supported | Supported |

## System Architecture

```mermaid
flowchart TD
    A[Image Upload or Live Camera] --> B[Flask Backend]
    B --> C[Image Preprocessing]
    C --> D[YOLOv8 Ripeness Detector]
    D --> E[Fruit Region Extraction]
    E --> F[YOLOv8 Fruit Classifier]
    D --> G[Prediction Fusion]
    F --> G
    G --> H[Confidence and Recommendations]
    H --> I[Interactive Dashboard]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Object Detection | YOLOv8n |
| Classification | YOLOv8n-cls |
| Backend | Flask |
| Image Processing | OpenCV and Pillow |
| Frontend | HTML, CSS, JavaScript |
| Training | Google Colab |
| Deep Learning | PyTorch |

## Dataset

The object detection dataset contains 1,068 images across nine fruit-ripeness categories.

| Split | Images |
|---|---:|
| Training | 847 |
| Validation | 148 |
| Testing | 73 |
| Total | 1,068 |

Dataset source: [Roboflow Universe – Fruit Ripeness](https://universe.roboflow.com/dongphets/fruit-ripeness-ffuvb)

## Model Performance

### Object Detection — Test Dataset

| Metric | Result |
|---|---:|
| Precision | 81.49% |
| Recall | 100% |
| mAP@50 | 98.55% |
| mAP@50:95 | 85.54% |

### Fruit Classification

Validation top-1 accuracy: 100%.

### Combined Model

An exploratory evaluation on nine external images produced eight correct fruit-and-ripeness predictions.

Sample result: 88.89%.

These results do not establish overall real-world accuracy or independent classifier test accuracy.

## Project Structure

```text
FruitSense-AI/
├── app.py
├── detector.py
├── models/
├── scripts/
│   ├── audit.py
│   ├── prepare.py
│   ├── train.py
│   └── evaluate.py
├── static/
│   ├── app.js
│   └── style.css
├── templates/
│   └── index.html
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/thanuja-reddy06/FruitSense-AI.git
cd FruitSense-AI
```

Create a virtual environment on Windows:

```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

### Model Setup

The application requires the following trained weights:

```text
models/ripeness_detector.pt
models/fruit_classifier.pt
```

Model weights are currently excluded pending redistribution and licensing review.

### Run the Application

After placing the required model files:

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Limitations

- Currently supports three fruit types.
- Predictions may be affected by lighting and background conditions.
- Unripe apple identification requires further improvement.
- CPU-based live inference may experience delays.
- Visual ripeness predictions cannot guarantee food safety.

## Future Enhancements

- Expanded fruit and vegetable dataset
- Improved generalization across real-world environments
- Mobile application integration
- Cloud deployment
- Model optimization
- Independent real-world evaluation

## Acknowledgements

- Ultralytics YOLO
- Roboflow Universe
- OpenCV
- PyTorch
- Google Colab

## Author

**Lekkala Thanuja Reddy**

GitHub: [thanuja-reddy06](https://github.com/thanuja-reddy06)

Developed as an academic AI and computer vision project.