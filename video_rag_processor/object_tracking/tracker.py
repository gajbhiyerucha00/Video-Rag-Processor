"""
Multi-object tracking (ByteTrack or BoT-SORT).

Wraps Ultralytics' real tracker implementations. It consumes `Detection` objects from the
detector and returns `TrackedObject`s with persistent track IDs. It does no detection itself.
"""
import inspect
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import TrackingConfig
from .detector import Detection
from .exceptions import TrackingError
from .utils import setup_logger


@dataclass(slots=True)
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]   # (x1, y1, x2, y2) of the matched detection


def _load_yaml(path: str) -> dict:
    try:
        from ultralytics.utils import YAML
        return dict(YAML.load(path))
    except ImportError:                       # older ultralytics releases
        from ultralytics.utils import yaml_load
        return dict(yaml_load(path))


class ObjectTracker:
    """One tracker instance per video (it is stateful). IDs restart at 1 for each instance."""

    def __init__(self, config: TrackingConfig, fps: float, class_names: Dict[int, str]):
        self.config = config
        self.class_names = class_names
        self.logger = setup_logger("ObjectTracker", config.log_level)

        try:
            from ultralytics.engine.results import Boxes
            from ultralytics.trackers.bot_sort import BOTSORT
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace
            from ultralytics.utils.checks import check_yaml
        except ImportError as exc:
            raise TrackingError(
                f"Tracking dependencies are missing ({exc}). Run: pip install ultralytics lap") from exc
        self._boxes_cls = Boxes

        # Tracker settings: Ultralytics' defaults, overridden by our config.
        params = _load_yaml(check_yaml(f"{config.tracker_type}.yaml"))
        effective_fps = fps / config.frame_stride
        self.track_buffer_frames = max(1, int(round(config.track_buffer_sec * effective_fps)))
        params.update(
            track_high_thresh=config.conf_threshold,
            track_low_thresh=config.low_conf_threshold,
            new_track_thresh=config.effective_new_track_thresh,
            track_buffer=self.track_buffer_frames,      # in PROCESSED frames
            match_thresh=config.match_thresh,
            fuse_score=config.fuse_score,
        )
        tracker_cls = BYTETracker
        if config.tracker_type == "botsort":
            tracker_cls = BOTSORT
            params.update(
                gmc_method=config.gmc_method,
                proximity_thresh=config.proximity_thresh,
                appearance_thresh=config.appearance_thresh,
                with_reid=False,                         # appearance ReID needs an extra model
            )
        args = IterableSimpleNamespace(**params)

        # Older ultralytics versions take (args, frame_rate) and scale track_buffer by frame_rate/30.
        # Passing 30 keeps track_buffer meaning "frames" in every version.
        kwargs = {"frame_rate": 30} if "frame_rate" in inspect.signature(tracker_cls.__init__).parameters else {}
        try:
            self._tracker = tracker_cls(args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"Could not create {config.tracker_type} tracker: {exc}") from exc

        self.logger.info("%s ready: track buffer=%d processed frames (%.1fs at %.1f fps)",
                         config.tracker_type, self.track_buffer_frames, config.track_buffer_sec, effective_fps)

    def reset(self) -> None:
        """Forget all tracks and restart IDs at 1."""
        self._tracker.reset()

    def update(self, detections: Sequence[Detection], frame: np.ndarray) -> List[TrackedObject]:
        """
        Feed one frame's detections (possibly empty) to the tracker and return the objects that
        are currently tracked. Call this for EVERY processed frame, including frames with no
        detections, so lost tracks age correctly.
        """
        height, width = frame.shape[:2]
        if detections:
            arr = np.array([[*d.bbox, d.confidence, d.class_id] for d in detections], dtype=np.float32)
        else:
            arr = np.zeros((0, 6), dtype=np.float32)

        try:
            out = np.asarray(self._tracker.update(self._boxes_cls(arr, (height, width)), frame))
        except Exception as exc:  # noqa: BLE001
            raise TrackingError(f"Tracker update failed: {exc}") from exc

        if out.size == 0:
            return []
        out = out.reshape(-1, out.shape[-1])
        if out.shape[1] != 8:
            raise TrackingError(f"Unexpected tracker output shape {out.shape}; expected N x 8.")

        tracked: List[TrackedObject] = []
        for x1, y1, x2, y2, track_id, score, class_id, det_idx in out:
            det_idx = int(det_idx)
            # Prefer the detector's own box over the tracker's Kalman-smoothed one.
            bbox = detections[det_idx].bbox if 0 <= det_idx < len(detections) else (
                float(x1), float(y1), float(x2), float(y2))
            class_id = int(class_id)
            tracked.append(TrackedObject(
                track_id=int(track_id),
                class_id=class_id,
                class_name=self.class_names.get(class_id, str(class_id)),
                confidence=float(score),
                bbox=bbox,
            ))
        return tracked