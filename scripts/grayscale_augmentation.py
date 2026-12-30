"""Grayscale Data Augmentation Script for FER-2013 / Custom Face Datasets.

Applies grayscale conversion, CLAHE contrast normalization (for better invariance
across African and darker skin tones), horizontal flips, and lighting shifts so
an existing emotion model can be fine-tuned on more balanced face data.

Usage:
    python scripts/grayscale_augmentation.py --input-dir ./raw_dataset --output-dir ./augmented_dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def augment_image(bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Generate grayscale and lighting-normalized variants of a face image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)

    flipped = cv2.flip(norm, 1)
    brighter = np.clip(norm.astype(np.int16) + 18, 0, 255).astype(np.uint8)
    darker = np.clip(norm.astype(np.int16) - 18, 0, 255).astype(np.uint8)

    return {
        "clahe": norm,
        "flip": flipped,
        "bright": brighter,
        "dark": darker,
    }


def process_dataset(input_dir: Path, output_dir: Path) -> int:
    """Walk class subfolders (e.g., happy/, sad/) and save augmented 64x64 grayscale faces."""
    supported = {".jpg", ".jpeg", ".png", ".webp"}
    written = 0

    for img_path in input_dir.rglob("*"):
        if img_path.suffix.lower() not in supported:
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        rel_parent = img_path.parent.relative_to(input_dir)
        target_folder = output_dir / rel_parent
        target_folder.mkdir(parents=True, exist_ok=True)

        for tag, variant in augment_image(bgr).items():
            resized = cv2.resize(variant, (64, 64), interpolation=cv2.INTER_AREA)
            out_file = target_folder / f"{img_path.stem}_{tag}.png"
            cv2.imwrite(str(out_file), resized)
            written += 1

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Grayscale CLAHE dataset augmentation for emotion fine-tuning.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    total = process_dataset(args.input_dir, args.output_dir)
    print(f"Created {total} augmented grayscale face images in {args.output_dir}")


if __name__ == "__main__":
    main()
