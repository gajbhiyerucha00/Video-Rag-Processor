"""License-plate *detection* (locating plates). Reading the text is plate_ocr.py.

A general COCO YOLO11 model cannot find plates; this needs a dedicated plate model
(YOLO weights) configured via ``plates.model_path``. An optional, low-reliability
OpenCV contour locator can be enabled as a fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .config import PlateConfig
from .exceptions import ModelLoadError, PlateModelNotFoundError
from .utils import BBox, bbox_area, get_logger, intersection_area

log = get_logger("plate_detector")


@dataclass
class PlateDetection:
    bbox: BBox                  # in the coordinates of the image passed to detect() (+offset)
    confidence: float
    method: str = "yolo"


class PlateDetector:
    def __init__(self, cfg: PlateConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self._model: Any = None
        self._allowed: Optional[set] = None
        self.method = "yolo"
        self._load()

    def _load(self) -> None:
        path = self.cfg.model_path
        if path and Path(path).exists():
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ModelLoadError("ultralytics is not installed") from exc
            try:
                self._model = YOLO(str(path))
            except Exception as exc:
                raise ModelLoadError(f"Cannot load plate model {path}: {exc}") from exc
            names = getattr(self._model, "names", {}) or {}
            plate_ids = {int(i) for i, n in names.items() if "plate" in str(n).lower()}
            self._allowed = plate_ids or None      # None => accept every class
            log.info("Plate model loaded: %s (classes=%s, device=%s)", path, list(names.values()), self.device)
            return
        if self.cfg.allow_opencv_fallback:
            self.method = "opencv_contour"
            log.warning("No plate model at %r; using OpenCV contour fallback (low reliability)", path)
            return
        raise PlateModelNotFoundError(
            f"Plate model not found ({path!r}). Set plates.model_path to YOLO plate weights, "
            "or enable plates.allow_opencv_fallback.")

    # ------------------------------------------------------------------ #
    def detect(self, image: np.ndarray, offset: Tuple[int, int] = (0, 0), max_plates: int = 0) -> List[PlateDetection]:
        dets = self._detect_yolo(image) if self._model is not None else self._detect_contours(image)
        dets.sort(key=lambda d: d.confidence, reverse=True)
        if max_plates:
            dets = dets[:max_plates]
        ox, oy = offset
        return [PlateDetection((d.bbox[0] + ox, d.bbox[1] + oy, d.bbox[2] + ox, d.bbox[3] + oy),
                               d.confidence, d.method) for d in dets]

    def _detect_yolo(self, image) -> List[PlateDetection]:
        try:
            half = self.device.startswith("cuda")
            res = self._model.predict(image, conf=self.cfg.model_conf, iou=self.cfg.model_iou,
                                      imgsz=self.cfg.imgsz, device=self.device, half=half, verbose=False)
        except Exception as exc:
            log.warning("Plate detector failed on an image: %s", exc)
            return []
        out: List[PlateDetection] = []
        for r in res:
            if r.boxes is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, conf, cls):
                if self._allowed is not None and int(k) not in self._allowed:
                    continue
                out.append(PlateDetection(tuple(float(v) for v in b), float(c), "yolo"))
        return out

    def _detect_contours(self, image) -> List[PlateDetection]:
        import cv2

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        edges = cv2.Canny(gray, 80, 200)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3)))
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = gray.shape[:2]
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if h == 0 or w < 40 or h < 12:
                continue
            ar, area_frac = w / h, (w * h) / float(W * H)
            fill = cv2.contourArea(c) / float(w * h)
            if 2.0 <= ar <= 6.5 and 0.002 <= area_frac <= 0.3 and fill > 0.5:
                out.append(PlateDetection((float(x), float(y), float(x + w), float(y + h)), 0.3, "opencv_contour"))
        return out


def associate_plate_to_vehicle(plate_bbox: BBox, vehicles: Sequence[Tuple[int, BBox]],
                               min_overlap: float = 0.6) -> Optional[int]:
    """Pick the vehicle that contains the plate.

    ``vehicles`` = [(track_id, bbox)]. A vehicle qualifies when at least ``min_overlap``
    of the plate area lies inside its box; among qualifiers the smallest box wins
    (avoids picking a large vehicle in front of / behind the right one).
    Returns None when nothing qualifies (the plate stays unassociated)."""
    area = bbox_area(plate_bbox)
    if area <= 0:
        return None
    best: Optional[Tuple[float, int]] = None
    for tid, vb in vehicles:
        if intersection_area(plate_bbox, vb) / area >= min_overlap:
            key = bbox_area(vb)
            if best is None or key < best[0]:
                best = (key, tid)
    return best[1] if best else None