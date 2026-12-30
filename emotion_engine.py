"""Pre-trained Facial Emotion Detection Engine (AffectNet EfficientNet-B0 + OpenCV YuNet).

Upgrades for high real-world accuracy across lighting and skin tones:
- Pre-trained HSEmotion EfficientNet-B0 (224x224, trained on AffectNet + AFEW)
- OpenCV YuNet deep face detector with 5-point facial landmark extraction
- Eye-landmark roll alignment so tilted faces are leveled before inference
- LAB luminance CLAHE normalization (boosts shadow contrast on darker skin tones
  without washing out facial color cues)
- Horizontal-flip Test-Time Augmentation (TTA) for steady, accurate predictions
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import requests
from PIL import Image

# Exact alphabetical class order of HSEmotion enet_b0_8_best_afew.onnx (AffectNet 8-class)
EMOTION_LABELS = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

MOOD_INTERPRETATION = {
    "happiness": ("Positive", "High energy"),
    "surprise": ("Alert", "High energy"),
    "neutral": ("Balanced", "Calm"),
    "sadness": ("Subdued", "Low energy"),
    "anger": ("Tense", "High energy"),
    "fear": ("Cautious", "Elevated"),
    "disgust": ("Averse", "Elevated"),
    "contempt": ("Skeptical", "Controlled"),
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "enet_b0_8_best_afew.onnx"
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"

MODEL_URLS = [
    "https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
    "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
]

YUNET_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
]


def _download_file(target: Path, urls: list[str], min_bytes: int) -> Path:
    if target.exists() and target.stat().st_size >= min_bytes:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for url in urls:
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            tmp_path = target.with_suffix(target.suffix + ".tmp")
            with tmp_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            if tmp_path.stat().st_size >= min_bytes:
                tmp_path.replace(target)
                return target
            tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Could not download {target.name} from any mirror: {last_error}")


def ensure_model_downloaded(model_path: Path = MODEL_PATH) -> Path:
    """Download the pre-trained AffectNet EfficientNet-B0 ONNX model once."""
    return _download_file(model_path, MODEL_URLS, min_bytes=5_000_000)


def ensure_yunet_downloaded(yunet_path: Path = YUNET_PATH) -> Path | None:
    """Download OpenCV Zoo's lightweight YuNet ONNX face detector (230 KB)."""
    try:
        return _download_file(yunet_path, YUNET_URLS, min_bytes=100_000)
    except Exception:
        return None


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities."""
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def preprocess_face_rgb(face_bgr: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    """Convert face crop to ImageNet-normalized (1, 3, 224, 224) float32 tensor.

    When apply_clahe is True, applies gentle CLAHE strictly to the LAB luminance
    channel so shadow detail on darker skin tones is enhanced while keeping
    natural RGB facial features intact.
    """
    img = face_bgr.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if apply_clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    chw = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
    norm = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return norm.reshape(1, 3, 224, 224)


# Backwards-compatible alias for unit tests
def preprocess_face_grayscale(face_bgr: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    return preprocess_face_rgb(face_bgr, apply_clahe=apply_clahe)


def _align_face_crop(
    bgr: np.ndarray,
    box: tuple[int, int, int, int],
    landmarks: list[dict[str, Any]],
) -> np.ndarray:
    """Tightly crop the face and level eye tilt when landmarks are present."""
    img_h, img_w = bgr.shape[:2]
    x, y, bw, bh = box

    if len(landmarks) >= 2:
        rx, ry = landmarks[0]["x"], landmarks[0]["y"]
        lx, ly = landmarks[1]["x"], landmarks[1]["y"]
        angle = math.degrees(math.atan2(ly - ry, lx - rx))
        if 1.5 < abs(angle) < 35.0:
            center = (x + bw / 2.0, y + bh / 2.0)
            rot = cv2.getRotationMatrix2D(center, angle, 1.0)
            bgr = cv2.warpAffine(
                bgr, rot, (img_w, img_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

    # Tight square-ish crop around the detected face (matches AffectNet training distribution)
    px = int(bw * 0.05)
    py = int(bh * 0.05)
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(img_w, x + bw + px)
    y2 = min(img_h, y + bh + py)
    return bgr[y1:y2, x1:x2]


class EmotionDetector:
    """Runs AffectNet EfficientNet-B0 emotion inference with eye alignment and TTA."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        resolved = ensure_model_downloaded(model_path)
        self.session = ort.InferenceSession(
            str(resolved), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.face_cascade = None
        self.yunet_path: Path | None = None

        if hasattr(cv2, "FaceDetectorYN"):
            self.yunet_path = ensure_yunet_downloaded()
        elif hasattr(cv2, "CascadeClassifier"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def detect_faces_with_landmarks(
        self, bgr_image: np.ndarray
    ) -> list[dict[str, Any]]:
        """Locate faces and 5-point landmarks using YuNet (OpenCV 5+) or Haar Cascade."""
        h, w = bgr_image.shape[:2]

        if self.yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path), "", (w, h), 0.70, 0.3, 5000
            )
            _, raw_faces = detector.detect(bgr_image)
            if raw_faces is None:
                return []
            found: list[dict[str, Any]] = []
            for row in raw_faces:
                x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                x = max(0, x)
                y = max(0, y)
                bw = min(w - x, bw)
                bh = min(h - y, bh)
                if bw <= 20 or bh <= 20:
                    continue
                landmarks = [
                    {"name": "right_eye", "x": float(row[4]), "y": float(row[5])},
                    {"name": "left_eye", "x": float(row[6]), "y": float(row[7])},
                    {"name": "nose", "x": float(row[8]), "y": float(row[9])},
                    {"name": "mouth_right", "x": float(row[10]), "y": float(row[11])},
                    {"name": "mouth_left", "x": float(row[12]), "y": float(row[13])},
                ]
                found.append(
                    {
                        "box": (x, y, bw, bh),
                        "det_score": round(float(row[14]), 3),
                        "landmarks": landmarks,
                    }
                )
            found.sort(key=lambda item: item["box"][2] * item["box"][3], reverse=True)
            return found

        if self.face_cascade is not None:
            gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
            )
            return [
                {
                    "box": (int(x), int(y), int(bw), int(bh)),
                    "det_score": 1.0,
                    "landmarks": [],
                }
                for (x, y, bw, bh) in faces
            ]

        return []

    def detect_faces(self, bgr_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        return [item["box"] for item in self.detect_faces_with_landmarks(bgr_image)]

    def predict_face_crop(
        self, face_bgr: np.ndarray, apply_clahe: bool = True, use_tta: bool = True
    ) -> dict[str, Any]:
        """Run AffectNet EfficientNet-B0 inference with horizontal-flip TTA."""
        tensor = preprocess_face_rgb(face_bgr, apply_clahe=apply_clahe)
        logits = self.session.run(None, {self.input_name: tensor})[0][0]

        if use_tta:
            flipped_bgr = cv2.flip(face_bgr, 1)
            tensor_flip = preprocess_face_rgb(flipped_bgr, apply_clahe=apply_clahe)
            logits_flip = self.session.run(None, {self.input_name: tensor_flip})[0][0]
            logits = 0.5 * (logits + logits_flip)

        probs = softmax(logits)
        scores = {
            label: round(float(prob) * 100.0, 2)
            for label, prob in zip(EMOTION_LABELS, probs)
        }
        sorted_scores = dict(
            sorted(scores.items(), key=lambda item: item[1], reverse=True)
        )
        top_emotion = next(iter(sorted_scores))
        valence, energy = MOOD_INTERPRETATION.get(top_emotion, ("Balanced", "Calm"))
        return {
            "emotion": top_emotion,
            "confidence": sorted_scores[top_emotion],
            "valence": valence,
            "energy": energy,
            "scores": sorted_scores,
        }

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        apply_clahe: bool = True,
        include_annotated: bool = True,
    ) -> dict[str, Any]:
        """Analyze raw image bytes, align detected faces, and return emotion telemetry."""
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        rgb = np.array(pil_img)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        img_h, img_w = bgr.shape[:2]

        detections = self.detect_faces_with_landmarks(bgr)
        used_fallback_crop = False

        if not detections:
            side = min(img_h, img_w)
            x0 = (img_w - side) // 2
            y0 = (img_h - side) // 2
            detections = [{"box": (x0, y0, side, side), "det_score": 0.0, "landmarks": []}]
            used_fallback_crop = True

        annotated = bgr.copy() if include_annotated else None
        results: list[dict[str, Any]] = []

        for det in detections:
            x, y, bw, bh = det["box"]
            crop = (
                bgr[y : y + bh, x : x + bw]
                if used_fallback_crop
                else _align_face_crop(bgr, (x, y, bw, bh), det["landmarks"])
            )
            pred = self.predict_face_crop(crop, apply_clahe=apply_clahe, use_tta=True)
            pred["box"] = {"x": x, "y": y, "w": bw, "h": bh}
            pred["landmarks"] = det["landmarks"]
            results.append(pred)

            if annotated is not None:
                color = (88, 209, 48) if not used_fallback_crop else (10, 214, 255)
                cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
                for lm in det["landmarks"]:
                    cv2.circle(annotated, (int(lm["x"]), int(lm["y"])), 3, color, -1)
                label_text = f"{pred['emotion'].title()} ({pred['confidence']:.1f}%)"
                cv2.putText(
                    annotated,
                    label_text,
                    (x, max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        preview_b64 = ""
        if annotated is not None:
            ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                preview_b64 = f"data:image/jpeg;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"

        primary = results[0]
        return {
            "faces_detected": 0 if used_fallback_crop else len(results),
            "used_fallback_crop": used_fallback_crop,
            "grayscale_clahe": apply_clahe,
            "model": "enet_b0_8_best_afew.onnx (AffectNet)",
            "tta_enabled": True,
            "image_size": {"width": img_w, "height": img_h},
            "primary_emotion": primary["emotion"],
            "primary_confidence": primary["confidence"],
            "primary_valence": primary["valence"],
            "primary_energy": primary["energy"],
            "results": results,
            "annotated_image": preview_b64,
        }
