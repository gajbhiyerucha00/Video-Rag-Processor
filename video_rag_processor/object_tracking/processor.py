"""
ObjectTrackingPipeline: video -> YOLO11 detection -> ByteTrack/BoT-SORT tracking -> trajectories.

    open video (validated, metadata) -> read frames ONE AT A TIME -> detect -> track
        -> store timestamped trajectories -> write JSON + CSV (+ optional annotated video)

Frames are streamed with OpenCV; the video is never loaded into memory. Timestamps use the same
`frame_index / fps` convention as the Phase 1 keyframes, so every result can be matched to them.
"""
import csv
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from .config import TrackingConfig
from .detector import YOLODetector
from .exceptions import (
    DetectionError, InvalidFrameError, InvalidVideoInputError, ObjectTrackingError, TrackingError,
)
from .tracker import ObjectTracker
from .trajectory import Trajectory, TrajectoryManager
from .utils import (
    InvalidVideoError, VideoMetadata, draw_tracks, extract_metadata, library_versions,
    open_video_capture, sanitize_filename, seconds_to_timestamp, setup_logger,
    validate_video_file, write_json_atomic,
)

SCHEMA_VERSION = "1.0"
CSV_COLUMNS = [
    "frame_index", "timestamp_sec", "timestamp", "track_id", "class_id", "class_name",
    "confidence", "x1", "y1", "x2", "y2", "cx", "cy",
]


class ObjectTrackingPipeline:
    """Reusable pipeline: create once (loads the model), then call process() for any number of videos."""

    def __init__(self, config: Optional[TrackingConfig] = None, detector: Optional[YOLODetector] = None):
        self.config = config or TrackingConfig()
        self.logger = setup_logger("ObjectTrackingPipeline", self.config.log_level)
        self.detector = detector or YOLODetector(self.config)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def process(self, video_path: str) -> dict:
        """
        Run detection + tracking on one video and save the results.

        Returns a dict with: video_name, video_metadata, summary, tracks (per-track summaries),
        failed_frames, output_files, and `trajectories` (list of Trajectory objects, in memory only).
        """
        started = time.time()
        path, cap, meta = self._open_video(video_path)
        video_name = sanitize_filename(path.name)
        out_dir = self.config.output_dir_for(video_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Tracking '%s': %.1fs, %.2f fps, %dx%d, %d frames (stride=%d, tracker=%s, device=%s)",
                         path.name, meta.duration_sec, meta.fps, meta.width, meta.height, meta.total_frames,
                         self.config.frame_stride, self.config.tracker_type, self.detector.device)

        tracker = ObjectTracker(self.config, meta.fps, self.detector.names)
        manager = TrajectoryManager(self.config.frame_stride)
        writer = self._open_writer(video_name, meta)
        try:
            stats, failed_frames = self._run(cap, meta, tracker, manager, writer)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        elapsed = time.time() - started
        trajectories = manager.get_trajectories(self.config.min_track_observations)
        stats.update(self._track_stats(manager, trajectories))
        stats["processing_time_sec"] = round(elapsed, 3)
        stats["processing_fps"] = round(stats["frames_processed"] / elapsed, 2) if elapsed > 0 else 0.0

        output_files = self._save(video_name, path, meta, tracker, stats, failed_frames, trajectories)
        self.logger.info(
            "Done in %.1fs (%.1f frames/s): %d frames processed, %d tracks %s, %d failed frames -> %s",
            elapsed, stats["processing_fps"], stats["frames_processed"], stats["num_tracks"],
            stats["tracks_by_class"], len(failed_frames), out_dir)

        return {
            "video_name": video_name,
            "video_metadata": meta.to_dict(),
            "summary": stats,
            "tracks": [t.summary() for t in trajectories],
            "failed_frames": failed_frames,
            "output_files": output_files,
            "trajectories": trajectories,
        }

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def _open_video(self, video_path: str):
        try:
            path = validate_video_file(str(video_path))
            cap = open_video_capture(path)
        except InvalidVideoError as exc:
            raise InvalidVideoInputError(str(exc)) from exc
        try:
            meta = extract_metadata(path, cap)
        except InvalidVideoError as exc:
            cap.release()
            raise InvalidVideoInputError(str(exc)) from exc
        return path, cap, meta

    def _open_writer(self, video_name: str, meta: VideoMetadata):
        if not self.config.save_annotated_video:
            return None
        out_path = self.config.annotated_video_path_for(video_name)
        # fps/stride keeps the annotated clip the same real-time length as the source.
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 meta.fps / self.config.frame_stride, (meta.width, meta.height))
        if not writer.isOpened():
            self.logger.warning("Could not open the annotated-video writer; continuing without it.")
            return None
        return writer

    # ------------------------------------------------------------------ #
    # Main loop (sequential, constant memory)
    # ------------------------------------------------------------------ #
    def _run(self, cap, meta: VideoMetadata, tracker: ObjectTracker, manager: TrajectoryManager, writer):
        cfg = self.config
        fps, stride, total = meta.fps, cfg.frame_stride, meta.total_frames
        stats = {
            "frames_total": total, "frames_processed": 0, "frames_skipped_by_stride": 0,
            "frames_failed": 0, "frames_without_detections": 0, "total_detections": 0,
            "total_low_confidence_detections": 0, "total_observations": 0,
        }
        failed_frames: List[dict] = []
        consecutive_failures = 0
        frame_idx = 0
        loop_start = time.time()

        def fail(index: int, reason: str) -> None:
            nonlocal consecutive_failures
            consecutive_failures += 1
            stats["frames_failed"] += 1
            failed_frames.append({"frame_index": index, "error": reason})
            self.logger.warning("Frame %d skipped: %s", index, reason)
            if consecutive_failures >= cfg.max_consecutive_failures:
                raise TrackingError(
                    f"Aborting: {consecutive_failures} consecutive frames failed (last: {reason}).")

        while True:
            if not cap.grab():                                    # cheap: no decode/retrieve yet
                if frame_idx >= total - 1:
                    break                                         # normal end of video
                try:
                    fail(frame_idx, "unreadable frame")
                except TrackingError:
                    self.logger.error("Too many consecutive unreadable frames; stopping early.")
                    break
                frame_idx += 1
                continue

            if frame_idx % stride != 0:
                stats["frames_skipped_by_stride"] += 1
                frame_idx += 1
                continue

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                try:
                    fail(frame_idx, "frame could not be decoded")
                except TrackingError:
                    self.logger.error("Too many consecutive undecodable frames; stopping early.")
                    break
                frame_idx += 1
                continue

            try:
                detections = self.detector.detect(frame)
                tracked = tracker.update(detections, frame)
            except (InvalidFrameError, DetectionError, TrackingError) as exc:
                fail(frame_idx, str(exc))
                frame_idx += 1
                continue
            consecutive_failures = 0

            timestamp_sec = frame_idx / fps
            strong = sum(d.confidence >= cfg.conf_threshold for d in detections)
            stats["total_detections"] += strong
            stats["total_low_confidence_detections"] += len(detections) - strong
            if not detections:
                stats["frames_without_detections"] += 1
            stats["total_observations"] += manager.update(frame_idx, timestamp_sec, tracked)
            stats["frames_processed"] += 1

            if writer is not None:
                writer.write(draw_tracks(frame, tracked, seconds_to_timestamp(timestamp_sec)))

            if stats["frames_processed"] % cfg.log_every_n_frames == 0:
                elapsed = time.time() - loop_start
                rate = stats["frames_processed"] / elapsed if elapsed > 0 else 0.0
                remaining = (total - frame_idx) / stride / rate if rate > 0 else 0.0
                self.logger.info("Frame %d/%d (%.1f%%) | %.1f frames/s | %d active tracks so far | ETA %.0fs",
                                 frame_idx, total, 100.0 * frame_idx / max(total, 1), rate,
                                 manager.num_tracks, remaining)
            frame_idx += 1

        return stats, failed_frames

    # ------------------------------------------------------------------ #
    # Output
    # ------------------------------------------------------------------ #
    @staticmethod
    def _track_stats(manager: TrajectoryManager, kept: List[Trajectory]) -> dict:
        return {
            "num_tracks": len(kept),
            "num_tracks_before_filtering": manager.num_tracks,
            "tracks_by_class": dict(Counter(t.class_name for t in kept)),
        }

    def _save(self, video_name: str, path: Path, meta: VideoMetadata, tracker: ObjectTracker,
              stats: dict, failed_frames: List[dict], trajectories: List[Trajectory]) -> Dict[str, str]:
        cfg = self.config
        config_dict = asdict(cfg)
        config_dict["resolved_device"] = self.detector.device
        config_dict["track_buffer_frames"] = tracker.track_buffer_frames

        summary_path = cfg.summary_path_for(video_name)
        trajectories_path = cfg.trajectories_path_for(video_name)
        csv_path = cfg.csv_path_for(video_name)

        write_json_atomic(summary_path, {
            "schema_version": SCHEMA_VERSION,
            "video_name": video_name,
            "video_metadata": meta.to_dict(),
            "processing_config": config_dict,
            "model_info": {
                "weights": str(self.detector.weights_path),
                "device": self.detector.device,
                "classes": {str(i): self.detector.names[i] for i in self.detector.class_ids},
                "libraries": library_versions(),
            },
            "summary": stats,
            "failed_frames": failed_frames,
            "tracks": [t.to_dict(include_points=False) for t in trajectories],
        })
        write_json_atomic(trajectories_path, {
            "schema_version": SCHEMA_VERSION,
            "video_name": video_name,
            "fps": meta.fps,
            "frame_stride": cfg.frame_stride,
            "coordinate_system": "pixels in the original video frame, origin at top-left",
            "tracks": [t.to_dict(include_points=True) for t in trajectories],
        })
        self._write_csv(csv_path, trajectories)

        files = {"summary": str(summary_path), "trajectories": str(trajectories_path), "csv": str(csv_path)}
        if cfg.save_annotated_video:
            files["annotated_video"] = str(cfg.annotated_video_path_for(video_name))
        return files

    @staticmethod
    def _write_csv(path: Path, trajectories: List[Trajectory]) -> None:
        rows = sorted(((p.frame_index, t.track_id, p) for t in trajectories for p in t.points),
                      key=lambda r: (r[0], r[1]))
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:   # newline="" avoids blank lines on Windows
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for frame_index, track_id, p in rows:
                writer.writerow([
                    frame_index, round(p.timestamp_sec, 3), seconds_to_timestamp(p.timestamp_sec),
                    track_id, p.class_id, p.class_name, round(p.confidence, 4),
                    round(p.bbox[0], 1), round(p.bbox[1], 1), round(p.bbox[2], 1), round(p.bbox[3], 1),
                    round(p.center[0], 1), round(p.center[1], 1),
                ])
        os.replace(tmp, path)