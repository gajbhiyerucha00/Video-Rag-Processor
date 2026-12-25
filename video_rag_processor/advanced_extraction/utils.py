"""Shared helpers: logging, time/frame maths, geometry, JSON/CSV IO, video access."""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .exceptions import StorageError, VideoReadError

LOGGER_NAME = "advanced_extraction"
BBox = Tuple[float, float, float, float]


# --------------------------------------------------------------------------- #
# Logging / device
# --------------------------------------------------------------------------- #
def get_logger(name: Optional[str] = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    for h in list(logger.handlers):
        if getattr(h, "_adv_extraction", False):
            logger.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    stream._adv_extraction = True  # type: ignore[attr-defined]
    logger.addHandler(stream)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        fh._adv_extraction = True  # type: ignore[attr-defined]
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def cuda_available() -> bool:
    try:
        import torch  # noqa: WPS433

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(pref: str = "auto") -> str:
    """Return 'cpu' or a CUDA device string. Falls back to CPU with a warning."""
    pref = (pref or "auto").lower()
    if pref == "cpu":
        return "cpu"
    ok = cuda_available()
    if pref == "auto":
        return "cuda:0" if ok else "cpu"
    if pref.startswith("cuda") or pref.isdigit():
        if ok:
            return pref if pref.startswith("cuda") else f"cuda:{pref}"
        get_logger().warning("CUDA requested (%s) but unavailable; using CPU", pref)
        return "cpu"
    return "cpu"


# --------------------------------------------------------------------------- #
# Time / angles / geometry
# --------------------------------------------------------------------------- #
def frame_to_time(frame: int, fps: float) -> float:
    return float(frame) / float(fps)


def time_to_frame(t: float, fps: float) -> int:
    return int(round(float(t) * float(fps)))


def wrap_angle_deg(a: float) -> float:
    """Wrap to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


_LABELS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]


def heading_to_label(heading_deg: Optional[float]) -> Optional[str]:
    """8-way label in *image* terms. Heading 0 = right, 90 = up on screen."""
    if heading_deg is None or not math.isfinite(heading_deg):
        return None
    return _LABELS[int(((heading_deg + 22.5) % 360.0) // 45.0)]


def bbox_area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def bbox_diag(b: BBox) -> float:
    return math.hypot(b[2] - b[0], b[3] - b[1])


def intersection_area(a: BBox, b: BBox) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a: BBox, b: BBox) -> float:
    inter = intersection_area(a, b)
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def pad_bbox(b: BBox, frac: float, width: int, height: int) -> Tuple[int, int, int, int]:
    w, h = b[2] - b[0], b[3] - b[1]
    x1 = int(max(0, math.floor(b[0] - w * frac)))
    y1 = int(max(0, math.floor(b[1] - h * frac)))
    x2 = int(min(width, math.ceil(b[2] + w * frac)))
    y2 = int(min(height, math.ceil(b[3] + h * frac)))
    return x1, y1, x2, y2


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def laplacian_sharpness(img: np.ndarray) -> float:
    import cv2

    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def evenly_subsample(items: Sequence[Any], max_items: int) -> List[Any]:
    """Keep first and last item, spread the rest evenly."""
    n = len(items)
    if max_items <= 0 or n <= max_items:
        return list(items)
    if max_items == 1:
        return [items[0]]
    idx = np.unique(np.linspace(0, n - 1, max_items).round().astype(int))
    return [items[i] for i in idx]


def sanitize_video_id(path_or_name: str | Path) -> str:
    stem = Path(path_or_name).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "video"


# --------------------------------------------------------------------------- #
# JSON / CSV
# --------------------------------------------------------------------------- #
def to_jsonable(obj: Any, ndigits: int = 6) -> Any:
    """Recursively convert to plain JSON types; NaN/inf become null."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return round(v, ndigits) if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), ndigits)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, ndigits) for v in obj]
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict(), ndigits)
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(asdict(obj), ndigits)
    return str(obj)


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise StorageError(f"Cannot write {path}: {exc}") from exc


def write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(to_jsonable(obj), indent=indent, ensure_ascii=False))


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> None:
    lines = [json.dumps(to_jsonable(r), ensure_ascii=False) for r in rows]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def write_csv(path: str | Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for r in rows:
        flat = {}
        for k in fieldnames:
            v = to_jsonable(r.get(k))
            flat[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else ("" if v is None else v)
        writer.writerow(flat)
    atomic_write_text(path, buf.getvalue())


# --------------------------------------------------------------------------- #
# Video access
# --------------------------------------------------------------------------- #
class VideoReader:
    """Frame-accurate-ish reader that avoids slow seeks for nearby frames.

    Timestamps are always ``frame_index / fps`` so they stay consistent with the
    rest of the pipeline.
    """

    SEEK_THRESHOLD = 30

    def __init__(self, path: str | Path):
        import cv2

        self._cv2 = cv2
        self.path = Path(path)
        if not self.path.exists():
            raise VideoReadError(f"Video not found: {self.path}")
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self.path}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps_assumed = not (math.isfinite(fps) and fps > 0)
        if self.fps_assumed:
            get_logger().warning("Video reports no FPS; assuming 25.0 (timestamps may be inaccurate)")
            fps = 25.0
        self.fps = fps
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._next = 0

    # ------------------------------------------------------------------ #
    def meta(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "file_name": self.path.name,
            "fps": self.fps,
            "fps_assumed": self.fps_assumed,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "duration_s": (self.frame_count / self.fps) if self.frame_count else None,
        }

    def read_frame(self, index: int) -> Optional[np.ndarray]:
        if index < 0 or (self.frame_count and index >= self.frame_count):
            return None
        if index != self._next:
            gap = index - self._next
            if self._next >= 0 and 0 < gap <= self.SEEK_THRESHOLD:
                for _ in range(gap):
                    if not self.cap.grab():
                        self._next = -1
                        return None
            else:
                self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._next = -1
            return None
        self._next = index + 1
        return frame

    def iter_sampled(self, step: int, start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, np.ndarray]]:
        """Sequentially decode, yielding every ``step``-th frame (cheap grab() in between)."""
        step = max(1, int(step))
        end = end if end is not None else (self.frame_count or None)
        if start != self._next:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while end is None or idx < end:
            if not self.cap.grab():
                break
            self._next = idx + 1
            if (idx - start) % step == 0:
                ok, frame = self.cap.retrieve()
                if ok and frame is not None:
                    yield idx, frame
            idx += 1

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()