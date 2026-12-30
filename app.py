"""FastAPI Web Server for the Facial Emotion Detection Agent."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from emotion_engine import EMOTION_LABELS, EmotionDetector

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="Facial Emotion Detection Agent",
    description="CSC 331 AI Project 1: Pre-trained FERPlus ONNX emotion detector for live webcam and uploaded images.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_detector: Optional[EmotionDetector] = None


def get_detector() -> EmotionDetector:
    global _detector
    if _detector is None:
        _detector = EmotionDetector()
    return _detector


class FramePayload(BaseModel):
    image_base64: str
    apply_clahe: bool = True
    include_annotated: bool = True


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model": "enet_b0_8_best_afew.onnx (AffectNet EfficientNet-B0)",
        "emotions": EMOTION_LABELS,
    }


@app.post("/api/predict")
async def predict_upload(
    file: UploadFile = File(...),
    apply_clahe: bool = Form(True),
) -> dict[str, object]:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    try:
        return get_detector().analyze_image_bytes(image_bytes, apply_clahe=apply_clahe)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc


@app.post("/api/predict-frame")
def predict_webcam_frame(payload: FramePayload) -> dict[str, object]:
    raw = payload.image_base64
    if "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(raw)
        return get_detector().analyze_image_bytes(
            image_bytes,
            apply_clahe=payload.apply_clahe,
            include_annotated=payload.include_annotated,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid webcam frame: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8001, reload=False)
