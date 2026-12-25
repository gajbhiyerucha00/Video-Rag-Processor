"""Configuration for the Phase 5 advanced extraction module.

All thresholds live here so nothing is hard-coded in the algorithms.
A config can be built in code, or loaded from a JSON file with
``PipelineConfig.from_json("config.json")``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .exceptions import ConfigError

SCHEMA_VERSION = "1.0"
VALID_MODES = ("auto", "cctv", "lecture", "all")
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]


# --------------------------------------------------------------------------- #
# Movement analysis
# --------------------------------------------------------------------------- #
@dataclass
class MovementConfig:
    reference_point: str = "center"          # "center" | "bottom_center"
    analyze_classes: Optional[List[str]] = None   # None = every class
    min_track_points: int = 8
    min_track_duration_s: float = 1.0
    max_gap_s: float = 1.0                   # a larger time gap splits a track
    position_smooth_s: float = 0.4           # centred moving-average window
    velocity_window_s: float = 0.6           # window for velocity estimation

    # Moving / stopped decision (with hysteresis: stop_* < move_*).
    # "relative": speed is measured in bbox-diagonals per second, which makes
    # thresholds independent of resolution and camera distance.
    speed_mode: str = "relative"             # "relative" | "absolute"
    stop_speed_rel: float = 0.10
    move_speed_rel: float = 0.20
    stop_speed_px_s: float = 15.0
    move_speed_px_s: float = 30.0

    pixels_per_meter: Optional[float] = None  # optional, enables km/h output

    def validate(self) -> None:
        if self.reference_point not in ("center", "bottom_center"):
            raise ConfigError("movement.reference_point must be 'center' or 'bottom_center'")
        if self.speed_mode not in ("relative", "absolute"):
            raise ConfigError("movement.speed_mode must be 'relative' or 'absolute'")
        if self.stop_speed_rel >= self.move_speed_rel or self.stop_speed_px_s >= self.move_speed_px_s:
            raise ConfigError("stop speed thresholds must be lower than move thresholds")


# --------------------------------------------------------------------------- #
# Event detection
# --------------------------------------------------------------------------- #
@dataclass
class EventConfig:
    # --- stopping -----------------------------------------------------------
    min_stop_duration_s: float = 1.0
    min_stop_samples: int = 3
    min_moving_before_stop_s: float = 0.5    # needed to call it "stopping"
    emit_stationary: bool = True             # objects that never moved
    stationary_min_duration_s: float = 3.0

    # --- turns / direction changes -----------------------------------------
    turn_rate_min_deg_s: float = 12.0        # angular rate that counts as "turning"
    rate_window_s: float = 0.6
    heading_smooth_s: float = 0.4
    turn_gap_tolerance_s: float = 0.3        # bridge short pauses in a turn
    min_consecutive_samples: int = 4         # multi-frame requirement
    turn_min_deg: float = 45.0               # net angle for left/right turn
    uturn_min_deg: float = 150.0
    direction_change_min_deg: float = 30.0   # "significant" direction change
    min_turn_duration_s: float = 0.4         # shorter => abrupt direction change
    max_turn_duration_s: float = 8.0         # longer => gradual curve
    min_turn_path_px: float = 8.0
    min_turn_path_rel: float = 0.3           # x bbox diagonal
    swerve_max_gap_s: float = 2.0
    # A change that happens (almost) within one chord of this length is abrupt: it is reported as a
    # direction_change instead of a turn (typical of tracker ID switches / jumps).
    abrupt_window_s: float = 0.4
    abrupt_fraction: float = 0.7
    # Set True if the footage is mirrored so that left/right must be swapped.
    invert_turn_direction: bool = False

    # --- straight movement --------------------------------------------------
    emit_straight: bool = True
    straight_tolerance_deg: float = 15.0
    min_straight_duration_s: float = 1.5
    min_straight_distance_px: float = 30.0
    straight_margin_s: float = 0.3

    # --- output -------------------------------------------------------------
    min_event_score: float = 0.0
    max_bboxes_per_event: int = 5
    max_trajectory_points: int = 200
    max_frame_refs: int = 50

    def validate(self) -> None:
        if self.turn_min_deg >= self.uturn_min_deg:
            raise ConfigError("event.turn_min_deg must be below uturn_min_deg")
        if self.direction_change_min_deg > self.turn_min_deg:
            raise ConfigError("event.direction_change_min_deg must not exceed turn_min_deg")
        if self.min_consecutive_samples < 2:
            raise ConfigError("event.min_consecutive_samples must be >= 2")


# --------------------------------------------------------------------------- #
# License plates
# --------------------------------------------------------------------------- #
@dataclass
class PlateConfig:
    # --- detection ----------------------------------------------------------
    model_path: Optional[str] = None         # YOLO plate weights (.pt)
    model_conf: float = 0.25
    model_iou: float = 0.45
    imgsz: int = 640
    allow_opencv_fallback: bool = False      # low-reliability contour locator
    detection_scope: str = "vehicle_crop"    # "vehicle_crop" | "full_frame"
    vehicle_classes: List[str] = field(default_factory=lambda: list(VEHICLE_CLASSES))
    vehicle_crop_padding: float = 0.05
    max_plates_per_vehicle: int = 2
    association_min_overlap: float = 0.6     # fraction of plate area inside vehicle bbox

    # --- frame selection ----------------------------------------------------
    max_frames_per_track: int = 12
    min_frame_gap: int = 3
    min_vehicle_area_px: int = 2500
    untracked_frame_stride: int = 10         # used when no tracks are available
    max_untracked_frames: int = 300

    # --- quality gating -----------------------------------------------------
    plate_padding: float = 0.08
    min_plate_width_px: int = 24
    min_plate_height_px: int = 8
    min_sharpness: float = 8.0               # Laplacian variance, below = rejected
    blurry_sharpness: float = 25.0           # below = flagged "blurry"

    # --- OCR ----------------------------------------------------------------
    ocr_engine: str = "easyocr"              # "easyocr" | "paddleocr" | "auto"
    languages: List[str] = field(default_factory=lambda: ["en"])
    target_height: int = 96
    max_upscaled_width: int = 640
    variants: List[str] = field(
        default_factory=lambda: ["raw", "clahe", "denoise_clahe", "otsu", "adaptive", "sharpen"]
    )
    early_stop_confidence: float = 0.9
    min_text_len: int = 4
    max_text_len: int = 12
    # Optional regexes (applied to the normalised text). Example:
    #   "^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$"
    plate_patterns: List[str] = field(default_factory=list)
    require_pattern: bool = False
    pattern_fix_max_swaps: int = 2           # O/0, I/1 ... corrections to reach a pattern

    # --- aggregation / storage ---------------------------------------------
    merge_edit_distance: int = 1
    store_min_confidence: float = 0.30       # below this a reading is dropped (logged)
    accept_confidence: float = 0.60          # >= this (+ repeat) => "confirmed"
    high_confidence: float = 0.85
    min_readings_confirm: int = 2
    max_observations_kept: int = 5
    save_crops: bool = True
    crops_subdir: str = "plate_crops"

    def validate(self) -> None:
        if self.detection_scope not in ("vehicle_crop", "full_frame"):
            raise ConfigError("plates.detection_scope must be 'vehicle_crop' or 'full_frame'")
        if self.ocr_engine not in ("easyocr", "paddleocr", "auto"):
            raise ConfigError("plates.ocr_engine must be easyocr, paddleocr or auto")
        if self.store_min_confidence > self.accept_confidence:
            raise ConfigError("plates.store_min_confidence must be <= accept_confidence")


# --------------------------------------------------------------------------- #
# Lecture / whiteboard OCR
# --------------------------------------------------------------------------- #
@dataclass
class LectureConfig:
    # --- OCR backend --------------------------------------------------------
    engine: str = "auto"                     # auto | paddleocr | tesseract | easyocr
    engine_order: List[str] = field(default_factory=lambda: ["paddleocr", "tesseract", "easyocr"])
    languages: List[str] = field(default_factory=lambda: ["en"])
    tesseract_cmd: Optional[str] = None      # e.g. r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    tesseract_psm_slide: int = 3
    tesseract_psm_whiteboard: int = 11

    # --- frame selection ----------------------------------------------------
    keyframes_file: Optional[str] = None     # Phase-2 keyframes JSON (optional)
    sample_interval_s: float = 2.0
    use_scene_change: bool = True
    scene_change_threshold: float = 0.04     # mean abs diff on a 160px grayscale
    max_unchanged_interval_s: float = 10.0   # force OCR at least this often
    start_s: float = 0.0
    end_s: Optional[float] = None
    max_frames: Optional[int] = None

    # --- preprocessing ------------------------------------------------------
    content_mode: str = "auto"               # auto | slide | whiteboard
    min_long_side: int = 1280
    max_long_side: int = 2400
    rotate_degrees: int = 0                  # 0 / 90 / 180 / 270
    auto_orientation: bool = False           # uses Tesseract OSD when available
    deskew: bool = False
    min_deskew_deg: float = 0.5
    max_deskew_deg: float = 15.0

    # --- cleaning -----------------------------------------------------------
    min_line_confidence: float = 0.45
    min_line_chars: int = 2
    max_nonalnum_ratio: float = 0.6
    drop_single_chars: bool = True

    # --- dedup / grouping ---------------------------------------------------
    line_similarity: float = 0.85
    segment_similarity: float = 0.60         # Jaccard of matched lines
    segment_containment: float = 0.70        # growth of the same slide / board
    max_segment_gap_s: float = 30.0

    # --- output -------------------------------------------------------------
    save_frame_level: bool = True

    def validate(self) -> None:
        if self.engine not in ("auto", "paddleocr", "tesseract", "easyocr"):
            raise ConfigError("lecture.engine must be auto, paddleocr, tesseract or easyocr")
        if self.content_mode not in ("auto", "slide", "whiteboard"):
            raise ConfigError("lecture.content_mode must be auto, slide or whiteboard")
        if self.rotate_degrees not in (0, 90, 180, 270):
            raise ConfigError("lecture.rotate_degrees must be 0, 90, 180 or 270")


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
@dataclass
class StorageConfig:
    output_root: str = "advanced_processed"
    write_json: bool = True
    write_csv: bool = True
    write_search_records: bool = True
    write_consolidated: bool = True
    json_indent: int = 2
    include_trajectories_in_csv: bool = False


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@dataclass
class PipelineConfig:
    mode: str = "auto"                        # auto | cctv | lecture | all
    # None => follow the mode default, True/False => force on/off.
    enable_movement: Optional[bool] = None
    enable_events: Optional[bool] = None
    enable_plates: Optional[bool] = None
    enable_lecture_ocr: Optional[bool] = None
    device: str = "auto"                      # auto | cpu | cuda | cuda:0
    log_level: str = "INFO"
    log_file: Optional[str] = None
    movement: MovementConfig = field(default_factory=MovementConfig)
    events: EventConfig = field(default_factory=EventConfig)
    plates: PlateConfig = field(default_factory=PlateConfig)
    lecture: LectureConfig = field(default_factory=LectureConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ConfigError(f"mode must be one of {VALID_MODES}")
        for sub in (self.movement, self.events, self.plates, self.lecture):
            sub.validate()

    def resolve_modules(self, mode: Optional[str] = None) -> Dict[str, bool]:
        """Final on/off state of each module for a *concrete* mode (cctv/lecture/all)."""
        mode = mode or self.mode
        if mode not in ("cctv", "lecture", "all"):
            raise ConfigError("resolve_modules needs a concrete mode: cctv, lecture or all")
        defaults = {
            "cctv": dict(movement=True, events=True, plates=True, lecture=False),
            "lecture": dict(movement=False, events=False, plates=False, lecture=True),
            "all": dict(movement=True, events=True, plates=True, lecture=True),
        }[mode]
        forced = dict(
            movement=self.enable_movement,
            events=self.enable_events,
            plates=self.enable_plates,
            lecture=self.enable_lecture_ocr,
        )
        out = {k: (defaults[k] if forced[k] is None else bool(forced[k])) for k in defaults}
        if out["events"]:
            out["movement"] = True            # events are built on movement analysis
        return out

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineConfig":
        data = dict(data or {})
        sections = {
            "movement": MovementConfig,
            "events": EventConfig,
            "plates": PlateConfig,
            "lecture": LectureConfig,
            "storage": StorageConfig,
        }
        built: Dict[str, Any] = {}
        for name, klass in sections.items():
            built[name] = _build(klass, data.pop(name, {}), name)
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ConfigError(f"Unknown top-level config keys: {sorted(unknown)}")
        cfg = cls(**data, **built)
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, path: str | Path) -> "PipelineConfig":
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot read config file {path}: {exc}") from exc

    def save_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def _build(klass, data: Dict[str, Any], section: str):
    data = dict(data or {})
    names = {f.name for f in fields(klass)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"Unknown keys in '{section}': {sorted(unknown)}")
    return klass(**data)