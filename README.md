# emotion-detection-agent

[![CI](https://github.com/https-william/emotion-detection-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/https-william/emotion-detection-agent/actions/workflows/ci.yml)

Facial emotion detector for live webcam feeds and uploaded photos. Runs a local FastAPI backend with ONNX Runtime and a browser camera overlay.

## How it works

Faces are detected with OpenCV's YuNet model (`face_detection_yunet_2023mar.onnx`), rotated flat using the eye landmarks, and normalized with CLAHE on the `L` channel in LAB color space so darker skin tones and uneven lighting do not wash out features. Each crop is resized to 224x224 RGB and passed through AffectNet EfficientNet-B0 (`enet_b0_8_best_afew.onnx`) with horizontal-flip test-time augmentation. Both ONNX models download into `models/` on first run.

Supported classes: `anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, `surprise`.

There is also an offline augmentation script in `scripts/grayscale_augmentation.py` for applying grayscale, CLAHE, flips, and brightness shifts to datasets like FER-2013 before fine-tuning.

## Endpoints

- `GET /api/health` returns server status, model info, and emotion labels.
- `POST /api/predict` takes an uploaded image file and returns probabilities, bounding box, landmarks, and an annotated JPEG.
- `POST /api/predict-frame` takes a base64 webcam frame for live browser inference.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8001` in a browser. To use the desktop OpenCV window instead:

```bash
python webcam_cli.py
```

## Tests

```bash
python -m pytest -v
```

---

Popoola William Ariseoluwa (`24AG034864`) · Financial Technology · CSC 331 · [MIT License](LICENSE)
