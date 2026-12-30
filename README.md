# Facial Emotion Detection Agent

**Student:** Popoola William Ariseoluwa  
**Course:** Financial Technology (CSC 331 — Artificial Intelligence)  
**Matric Number:** `24AG034864`

A Python AI agent built for **CSC 331 (Artificial Intelligence)** that detects facial emotions from a live webcam feed or an uploaded face photo.

## How it works

Instead of training a deep neural network from scratch, this project loads the pre-trained **FERPlus ONNX model** (`emotion-ferplus-8.onnx`) with OpenCV face detection. On first run, the model downloads automatically and caches locally in `models/`.

Before inference, each detected face is converted to a 64x64 grayscale image with optional **CLAHE (Contrast Limited Adaptive Histogram Equalization)**. Grayscaling removes skin-tone color bias and improves facial-feature contrast across varied lighting conditions, including darker skin tones.

The model classifies eight emotions: `neutral`, `happiness`, `surprise`, `sadness`, `anger`, `disgust`, `fear`, and `contempt`.

## Project structure

- `emotion_engine.py`: Pre-trained ONNX model loader, Haar Cascade face detector, grayscale CLAHE preprocessing, and inference logic.
- `app.py`: FastAPI backend serving the web app and JSON prediction endpoints (`/api/predict`, `/api/predict-frame`, `/api/health`).
- `static/index.html`: Browser UI supporting both drag-and-drop photo uploads and live webcam capture.
- `webcam_cli.py`: Standalone OpenCV webcam demo for terminal use.
- `scripts/grayscale_augmentation.py`: Dataset augmentation script for grayscaling, CLAHE normalization, flipping, and brightness shifts on Kaggle/UCI emotion datasets (such as FER-2013) before fine-tuning.
- `tests/test_emotion_engine.py`: Automated pytest suite.

## Quick start

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8001` in your browser to upload a photo or test with your webcam.

To run the standalone OpenCV webcam window:

```bash
python webcam_cli.py
```

To run the automated tests:

```bash
pytest -v
```
