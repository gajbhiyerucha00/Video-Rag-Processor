"""
Helpers for the object tracking module.

Reuses the existing Phase 1 components (video validation, metadata extraction,
timestamp formatting, atomic JSON writes) so timestamps and folder names stay
identical across phases. All coupling to `video_processor` lives in this file.
"""
import math
from typing import Sequence, Tuple

import cv2
import numpy as np

from video_processor.metadata_extractor import (  # noqa: F401  (re-exported)
    InvalidVideoError,
    VideoMetadata,
    extract_metadata,
    open_video_capture,
    validate_video_file,
)
from video_processor.utils import (  # noqa: F401  (re-exported)
    sanitize_filename,
    seconds_to_timestamp,
    seconds_to_timestamp_ms,
    setup_logger,
    write_json_atomic,
)

from .exceptions import ConfigurationError

BBox = Tuple[float, float, float, float]


def bbox_center(bbox: Sequence[float]) -> Tuple[float, float]:
    """Center (cx, cy) of an (x1, y1, x2, y2) box."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def clip_bbox(bbox: Sequence[float], width: int, height: int) -> BBox:
    """Clamp an (x1, y1, x2, y2) box to the frame bounds."""
    x1, y1, x2, y2 = bbox
    return (
        float(min(max(x1, 0.0), width)),
        float(min(max(y1, 0.0), height)),
        float(min(max(x2, 0.0), width)),
        float(min(max(y2, 0.0), height)),
    )


def euclidean(p: Sequence[float], q: Sequence[float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def resolve_device(requested: str) -> str:
    """
    Turn the configured device into a concrete one. "auto" -> CUDA if available, else CPU.
    An explicit "cuda"/"cuda:N" request fails loudly if CUDA is not available.
    """
    import torch  # lazy: keeps config/trajectory code importable without torch

    requested = str(requested)
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ConfigurationError(
                f"device={requested!r} requested but CUDA is not available. "
                f"Use device='cpu' or 'auto', or install a CUDA-enabled PyTorch."
            )
        return "cuda:0" if requested == "cuda" else requested
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ConfigurationError("device='mps' requested but MPS is not available.")
        return "mps"
    return "cpu"


def library_versions() -> dict:
    """Versions of the libraries that affect results (for reproducibility)."""
    versions = {"numpy": np.__version__, "opencv": cv2.__version__}
    try:
        import torch
        versions["torch"] = torch.__version__
    except ImportError:
        versions["torch"] = None
    try:
        import ultralytics
        versions["ultralytics"] = ultralytics.__version__
    except ImportError:
        versions["ultralytics"] = None
    return versions


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    return (37 * track_id) % 200 + 55, (91 * track_id) % 200 + 55, (17 * track_id + 120) % 200 + 55


def draw_tracks(frame: np.ndarray, objects, timestamp_label: str = "") -> np.ndarray:
    """Draw boxes + '#id class conf' labels on a copy-safe frame (modifies `frame` in place)."""
    for obj in objects:
        x1, y1, x2, y2 = (int(round(v)) for v in obj.bbox)
        color = _color_for_id(obj.track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"#{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - th - baseline, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + baseline), color, -1)
        cv2.putText(frame, label, (x1 + 2, top + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if timestamp_label:
        cv2.putText(frame, timestamp_label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame