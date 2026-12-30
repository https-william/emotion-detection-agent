# Facial Emotion Detection Agent

[![CI](https://github.com/https-william/emotion-detection-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/https-william/emotion-detection-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-AffectNet_B0-005CED)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Real-time facial emotion recognition engine and browser Vision HUD powered by **AffectNet EfficientNet-B0** (`enet_b0_8_best_afew.onnx`) and **OpenCV YuNet** 5-point facial landmark detection. Runs live on webcam feeds or uploaded images with eye-landmark roll alignment, LAB luminance CLAHE normalization, and horizontal-flip test-time augmentation.

## Architecture

```mermaid
flowchart LR
    A[Webcam Frame / Upload] --> B[OpenCV YuNet Face Detector]
    B --> C[5-Point Landmark Roll Alignment]
    C --> D[LAB Luminance CLAHE Normalization]
    D --> E[AffectNet EfficientNet-B0 ONNX 224x224]
    E --> F[Horizontal-Flip TTA + Softmax]
    F --> G[FastAPI JSON + Vision HUD Overlay]
```

## Key Engineering Highlights

- **High-accuracy AffectNet EfficientNet-B0 (224x224 RGB):** Replaces legacy 64x64 grayscale classifiers with an 8-class AffectNet model (`anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, `surprise`) that downloads and caches automatically in `models/` on first run.
- **5-point landmark alignment:** Uses OpenCV Zoo's `face_detection_yunet_2023mar.onnx` to locate left/right eye coordinates and deskew tilted heads before cropping.
- **Skin-tone & low-light resilience:** Applies CLAHE strictly to the luminance (`L`) channel in `CIE LAB` color space, balancing harsh shadows and darker skin tones without distorting RGB skin color features. Includes a standalone `scripts/grayscale_augmentation.py` pipeline for preparing grayscale/CLAHE training sets (e.g., FER-2013).
- **Real-time browser Vision HUD:** Full-viewport live webcam interface with HTML5 canvas face brackets, 5-point landmark dots, EMA probability smoothing, an SVG confidence stability sparkline, and drag-and-drop image inspection.

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, active model metadata, and supported emotion classes |
| `POST` | `/api/predict` | Multipart image upload; returns emotion probabilities, bounding box, landmarks, and annotated JPEG |
| `POST` | `/api/predict-frame` | Base64 webcam frame endpoint for continuous real-time HUD streaming |

## Project Layout

```text
emotion-detection-agent/
├── app.py                            # FastAPI server and REST endpoints
├── emotion_engine.py                 # YuNet detector, eye alignment, LAB CLAHE, AffectNet B0 ONNX inference
├── static/index.html                 # Real-time Vision HUD (live camera + photo upload)
├── webcam_cli.py                     # Standalone OpenCV desktop webcam runner
├── scripts/grayscale_augmentation.py # Offline grayscale/CLAHE dataset augmentation utility
├── tests/test_emotion_engine.py      # Automated pytest suite
└── requirements.txt
```

## Quick Start

```bash
git clone https://github.com/https-william/emotion-detection-agent.git
cd emotion-detection-agent
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8001` in your browser.

To run the terminal OpenCV window or automated tests:

```bash
python webcam_cli.py
pytest -v
```

## Author & Context

Built by **Popoola William Ariseoluwa** (Financial Technology, Matric No: `24AG034864`) as part of applied AI systems coursework (`CSC 331`, Covenant University). Released under the [MIT License](LICENSE).
