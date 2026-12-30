"""Live OpenCV Webcam Emotion Detection CLI.

Usage:
    python webcam_cli.py
Press 'q' to quit.
"""

from __future__ import annotations

import cv2

from emotion_engine import EmotionDetector


def main() -> None:
    detector = EmotionDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (device 0).")

    print("Webcam active. Press 'q' in the video window to exit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            faces = detector.detect_faces(frame)
            for (x, y, w, h) in faces:
                crop = frame[y : y + h, x : x + w]
                pred = detector.predict_face_crop(crop, apply_clahe=True)
                label = f"{pred['emotion'].title()} ({pred['confidence']:.1f}%)"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (34, 197, 94), 2)
                cv2.putText(
                    frame,
                    label,
                    (x, max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (34, 197, 94),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("CSC 331 Emotion Detection Agent", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
