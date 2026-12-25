"""Object Detection & Tracking (Phase 4): YOLO11 + ByteTrack/BoT-SORT + trajectory storage."""
from .config import DEFAULT_TARGET_CLASSES, SUPPORTED_TRACKERS, TrackingConfig
from .detector import Detection, YOLODetector
from .exceptions import (
    ConfigurationError, DetectionError, InvalidFrameError, InvalidVideoInputError,
    ModelLoadError, ObjectTrackingError, TrackingError,
)
from .processor import ObjectTrackingPipeline
from .tracker import ObjectTracker, TrackedObject
from .trajectory import TrackPoint, Trajectory, TrajectoryManager

__all__ = [
    "TrackingConfig", "DEFAULT_TARGET_CLASSES", "SUPPORTED_TRACKERS",
    "YOLODetector", "Detection", "ObjectTracker", "TrackedObject",
    "Trajectory", "TrajectoryManager", "TrackPoint", "ObjectTrackingPipeline",
    "ObjectTrackingError", "ConfigurationError", "InvalidVideoInputError", "ModelLoadError",
    "InvalidFrameError", "DetectionError", "TrackingError",
]