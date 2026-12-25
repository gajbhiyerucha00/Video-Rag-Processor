"""
YOLO11 object detector.

Only detects: it returns `Detection` objects for a single frame and knows nothing about
tracking, trajectories or video files. Boxes are (x1, y1, x2, y2) in original-frame pixels.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import TrackingConfig
from .exceptions import (
    ConfigurationError, DetectionError, InvalidFrameError, ModelLoadError,
)
from .utils import clip_bbox, resolve_device, setup_logger


@dataclass(slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]   # (x1, y1, x2, y2)

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 1) for v in self.bbox],
        }


class YOLODetector:
    """Loads YOLO11 weights once and runs real inference on BGR frames (as read by OpenCV)."""

    def __init__(self, config: TrackingConfig):
        self.config = config
        self.logger = setup_logger("YOLODetector", config.log_level)
        self.device = resolve_device(config.device)
        self.half = bool(config.half and self.device.startswith("cuda"))
        if config.half and not self.half:
            self.logger.warning("half=True is only supported on CUDA; running in FP32 on %s.", self.device)

        self.weights_path = self._resolve_weights(config.model_path, config.weights_dir)
        self.model = self._load_model(self.weights_path)

        self.names: Dict[int, str] = {int(k): str(v) for k, v in dict(self.model.names).items()}
        self.class_ids: List[int] = self._resolve_class_ids(config.target_classes)
        # Run the detector at the LOW threshold so the tracker also receives weak detections
        # (they can keep an existing track alive; only strong ones can start a track).
        self.inference_conf = config.low_conf_threshold
        self.logger.info(
            "YOLO ready: weights=%s device=%s classes=%s conf>=%.2f (tracks start at >=%.2f) iou=%.2f",
            self.weights_path, self.device, [self.names[i] for i in self.class_ids],
            self.inference_conf, config.conf_threshold, config.iou_threshold,
        )

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _resolve_weights(self, model_path: str, weights_dir: str) -> str:
        path = Path(model_path)
        if path.exists():
            return str(path)
        if path.parent == Path("."):  # bare name such as "yolo11n.pt": look in / download to weights_dir
            target = Path(weights_dir) / path.name
            if target.exists():
                return str(target)
            try:
                from ultralytics.utils.downloads import attempt_download_asset
                self.logger.info("Weights '%s' not found locally; downloading to %s ...", path.name, target)
                local = Path(attempt_download_asset(str(target)))
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(
                    f"Could not download weights '{path.name}': {exc}. Check your internet connection, "
                    f"or download the file manually and set model_path to its location."
                ) from exc
            if local.exists():
                return str(local)
        raise ModelLoadError(f"YOLO weights not found: {model_path!r}")

    def _load_model(self, weights: str):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError("ultralytics is not installed. Run: pip install ultralytics lap") from exc
        try:
            model = YOLO(weights)
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"Failed to load YOLO weights '{weights}': {exc}") from exc
        if getattr(model, "task", "detect") != "detect":
            raise ModelLoadError(f"Weights '{weights}' are for task {model.task!r}; a detection model is required.")
        return model

    def _resolve_class_ids(self, class_names) -> List[int]:
        by_name = {name: cid for cid, name in self.names.items()}
        missing = [n for n in class_names if n not in by_name]
        if missing:
            raise ConfigurationError(
                f"Classes {missing} are not known to this model. Available: {sorted(by_name)}")
        return [by_name[n] for n in class_names]

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_frame(frame) -> None:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            shape = getattr(frame, "shape", None)
            raise InvalidFrameError(f"Expected a non-empty HxWx3 BGR frame, got {type(frame).__name__} {shape}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect target objects in one BGR frame. Returns [] when nothing is found."""
        self._check_frame(frame)
        height, width = frame.shape[:2]
        kwargs = dict(
            conf=self.inference_conf,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            device=self.device,
            classes=self.class_ids,
            max_det=self.config.max_det,
            verbose=False,
        )
        if self.half:   # only pass when enabled: recent ultralytics versions warn about the argument
            kwargs["half"] = True
        try:
            results = self.model.predict(frame, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise DetectionError(f"YOLO inference failed: {exc}") from exc

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)

        detections: List[Detection] = []
        for box, score, class_id in zip(xyxy, conf, cls):
            x1, y1, x2, y2 = clip_bbox(box, width, height)
            if x2 <= x1 or y2 <= y1:      # degenerate box after clipping
                continue
            detections.append(Detection(
                class_id=int(class_id),
                class_name=self.names.get(int(class_id), str(int(class_id))),
                confidence=float(score),
                bbox=(x1, y1, x2, y2),
            ))
        return detections