"""Configuration for the Object Detection & Tracking module."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .exceptions import ConfigurationError

SUPPORTED_TRACKERS = ("bytetrack", "botsort")

# COCO class names (YOLO11 default weights). Vehicles + people.
DEFAULT_TARGET_CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")

_DEVICE_RE = re.compile(r"^(auto|cpu|mps|cuda(:\d+)?)$")


@dataclass
class TrackingConfig:
    # --- Model ---
    model_path: str = "yolo11n.pt"      # bare official name -> auto-downloaded into weights_dir
    weights_dir: str = "models"         # where auto-downloaded weights are stored
    device: str = "auto"                # "auto" | "cpu" | "cuda" | "cuda:0" | "mps"
    half: bool = False                  # FP16 inference (CUDA only)
    imgsz: int = 640                    # inference image size
    max_det: int = 300                  # max detections per frame
    target_classes: Tuple[str, ...] = DEFAULT_TARGET_CLASSES

    # --- Detection thresholds ---
    # conf_threshold: detections at/above this can START and confirm tracks.
    # low_conf_threshold: weaker detections (>= this) are still given to the tracker so an
    #   existing track can survive occlusion/blur (ByteTrack's second association step).
    #   Set equal to conf_threshold to disable.
    conf_threshold: float = 0.25
    low_conf_threshold: float = 0.1
    iou_threshold: float = 0.5          # NMS IoU threshold

    # --- Tracking ---
    tracker_type: str = "bytetrack"     # "bytetrack" | "botsort"
    track_buffer_sec: float = 2.0       # how long a lost track is kept before it is dropped
    match_thresh: float = 0.8           # association threshold
    new_track_thresh: Optional[float] = None   # None -> conf_threshold
    fuse_score: bool = True
    gmc_method: str = "sparseOptFlow"   # BoT-SORT camera-motion compensation
    proximity_thresh: float = 0.5       # BoT-SORT
    appearance_thresh: float = 0.8      # BoT-SORT

    # --- Sampling / filtering ---
    frame_stride: int = 1               # process every Nth frame (1 = every frame)
    min_track_observations: int = 1     # drop tracks seen fewer times than this from the output

    # --- Output ---
    output_root: str = "processed_videos"
    output_subdir: str = "tracking"
    summary_filename: str = "tracking_summary.json"
    trajectories_filename: str = "trajectories.json"
    csv_filename: str = "tracked_objects.csv"
    annotated_video_filename: str = "annotated.mp4"
    save_annotated_video: bool = False

    # --- Robustness / logging ---
    max_consecutive_failures: int = 30
    log_every_n_frames: int = 100
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        self.target_classes = tuple(self.target_classes)
        self.tracker_type = str(self.tracker_type).lower()
        self.validate()

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        def require(cond: bool, msg: str) -> None:
            if not cond:
                raise ConfigurationError(msg)

        require(self.tracker_type in SUPPORTED_TRACKERS,
                f"tracker_type must be one of {SUPPORTED_TRACKERS}, got {self.tracker_type!r}")
        require(bool(_DEVICE_RE.match(str(self.device))),
                f"device must be 'auto', 'cpu', 'mps', 'cuda' or 'cuda:N', got {self.device!r}")
        require(0.0 < self.conf_threshold <= 1.0, f"conf_threshold must be in (0, 1], got {self.conf_threshold}")
        require(0.0 < self.low_conf_threshold <= self.conf_threshold,
                f"low_conf_threshold must be in (0, conf_threshold], got {self.low_conf_threshold}")
        require(0.0 < self.iou_threshold <= 1.0, f"iou_threshold must be in (0, 1], got {self.iou_threshold}")
        require(self.new_track_thresh is None or 0.0 < self.new_track_thresh <= 1.0,
                f"new_track_thresh must be None or in (0, 1], got {self.new_track_thresh}")
        require(self.track_buffer_sec > 0, f"track_buffer_sec must be > 0, got {self.track_buffer_sec}")
        require(self.imgsz > 0, f"imgsz must be > 0, got {self.imgsz}")
        require(self.max_det >= 1, f"max_det must be >= 1, got {self.max_det}")
        require(self.frame_stride >= 1, f"frame_stride must be >= 1, got {self.frame_stride}")
        require(self.min_track_observations >= 1,
                f"min_track_observations must be >= 1, got {self.min_track_observations}")
        require(self.max_consecutive_failures >= 1, "max_consecutive_failures must be >= 1")
        require(self.log_every_n_frames >= 1, "log_every_n_frames must be >= 1")
        require(len(self.target_classes) > 0, "target_classes must not be empty")

    @property
    def effective_new_track_thresh(self) -> float:
        return self.new_track_thresh if self.new_track_thresh is not None else self.conf_threshold

    # ---- output locations (same <root>/<video_name>/ layout as the earlier phases) ----
    def output_dir_for(self, video_name: str) -> Path:
        return Path(self.output_root) / video_name / self.output_subdir

    def summary_path_for(self, video_name: str) -> Path:
        return self.output_dir_for(video_name) / self.summary_filename

    def trajectories_path_for(self, video_name: str) -> Path:
        return self.output_dir_for(video_name) / self.trajectories_filename

    def csv_path_for(self, video_name: str) -> Path:
        return self.output_dir_for(video_name) / self.csv_filename

    def annotated_video_path_for(self, video_name: str) -> Path:
        return self.output_dir_for(video_name) / self.annotated_video_filename