"""Shared test helpers: build test videos from the REAL photo bundled with Ultralytics (bus + people).

Nothing here fakes detections or track IDs; videos are just real image content with known motion,
so the real YOLO11 detector and real tracker can be checked against ground truth.
"""
import unittest
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

CANVAS_W, CANVAS_H = 1280, 720


def real_photo() -> np.ndarray:
    """The bundled bus/people photo, or skip the test if this Ultralytics install lacks it."""
    try:
        from ultralytics.utils import ASSETS
    except ImportError as exc:
        raise unittest.SkipTest(f"ultralytics not installed: {exc}")
    path = Path(ASSETS) / "bus.jpg"
    img = cv2.imread(str(path))
    if img is None:
        raise unittest.SkipTest(f"bundled test photo not found at {path}")
    return img


def make_sliding_video(path: Path, n_frames: int = 30, fps: int = 10, step: int = 3,
                       blank_frames: Sequence[int] = ()) -> Path:
    """
    Real photo (scaled to 600 px tall) pasted on a black canvas and shifted `step` px to the right
    every frame, so every object has a KNOWN motion of +step px/frame in x and 0 in y.
    Frames listed in `blank_frames` are fully black (objects temporarily vanish).
    """
    photo = real_photo()
    scale = 600 / photo.shape[0]
    photo = cv2.resize(photo, (int(photo.shape[1] * scale), 600), interpolation=cv2.INTER_AREA)
    ph, pw = photo.shape[:2]

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (CANVAS_W, CANVAS_H))
    for i in range(n_frames):
        canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        if i not in blank_frames:
            x0 = 100 + i * step
            canvas[60:60 + ph, x0:x0 + pw] = photo
        writer.write(canvas)
    writer.release()
    return path


def make_blank_video(path: Path, n_frames: int = 15, fps: int = 10) -> Path:
    """Dark gradient frames with no people or vehicles in them."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    base = np.tile(np.linspace(10, 60, 640, dtype=np.uint8), (480, 1))
    frame = np.dstack([base, base, base])
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()
    return path