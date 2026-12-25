"""Plate recognition pipeline: frame selection -> plate detection -> association -> OCR -> merge.

Kept separate from lecture OCR on purpose. Two scopes:
* ``vehicle_crop``: plates are searched inside each tracked vehicle's box (best association).
* ``full_frame``: plates are detected on the full frame and matched to vehicles by containment.
Without tracks, full-frame detection runs on sampled frames and plates stay unassociated.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import PlateConfig
from .exceptions import ExtractionError
from .plate_detector import PlateDetector, associate_plate_to_vehicle
from .plate_ocr import (PlateAggregator, PlateObservation, PlateOCR, PlateRecord, assess_plate_quality)
from .track_loader import Track, TrackPoint, TrackSet
from .utils import (BBox, VideoReader, bbox_area, get_logger, pad_bbox)

log = get_logger("plate_pipeline")


@dataclass
class PlateRunResult:
    records: List[PlateRecord] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    skipped: List[Dict[str, Any]] = field(default_factory=list)


def select_candidate_frames(track: Track, cfg: PlateConfig, width: int, height: int) -> List[TrackPoint]:
    """Pick the frames most likely to show a readable plate: big box, confident, not cut by the border.
    Greedy best-first with a minimum frame gap so the picks are spread over the track."""
    scored = []
    for p in track.points:
        if p.bbox is None or bbox_area(p.bbox) < cfg.min_vehicle_area_px:
            continue
        s = np.sqrt(bbox_area(p.bbox)) * p.confidence
        x1, y1, x2, y2 = p.bbox
        if x1 <= 2 or y1 <= 2 or (width and x2 >= width - 2) or (height and y2 >= height - 2):
            s *= 0.6
        scored.append((s, p))
    scored.sort(key=lambda sp: sp[0], reverse=True)
    chosen: List[TrackPoint] = []
    for _, p in scored:
        if all(abs(p.frame - q.frame) >= cfg.min_frame_gap for q in chosen):
            chosen.append(p)
        if len(chosen) >= cfg.max_frames_per_track:
            break
    return sorted(chosen, key=lambda p: p.frame)


class PlateRecognitionPipeline:
    def __init__(self, cfg: PlateConfig, device: str = "cpu", detector: Optional[PlateDetector] = None,
                 ocr: Optional[PlateOCR] = None):
        self.cfg = cfg
        self.device = device
        self.detector = detector or PlateDetector(cfg, device)   # raises PlateModelNotFoundError
        self.ocr = ocr or PlateOCR(cfg, device)

    # ------------------------------------------------------------------ #
    def run(self, reader: VideoReader, trackset: Optional[TrackSet], video_id: str,
            output_dir: Optional[Path] = None) -> PlateRunResult:
        cfg = self.cfg
        res = PlateRunResult()
        stats = Counter()
        agg = PlateAggregator(cfg, video_id)
        fps = reader.fps

        vehicle_tracks = trackset.vehicle_tracks(cfg.vehicle_classes) if trackset else []
        track_class = {t.track_id: t.object_class for t in vehicle_tracks}
        by_frame_all: Dict[int, List[Tuple[int, BBox]]] = defaultdict(list)    # all vehicles per frame
        for t in vehicle_tracks:
            for p in t.points:
                if p.bbox is not None:
                    by_frame_all[p.frame].append((t.track_id, p.bbox))

        work: Dict[int, List[Tuple[Optional[int], Optional[BBox]]]] = defaultdict(list)
        if trackset:
            if not vehicle_tracks:
                res.skipped.append({"reason": "no vehicle tracks", "classes": cfg.vehicle_classes})
                log.warning("No tracks of classes %s; plate recognition skipped", cfg.vehicle_classes)
            for t in vehicle_tracks:
                picks = select_candidate_frames(t, cfg, reader.width, reader.height)
                if not picks:
                    res.skipped.append({"track_id": t.track_id, "reason": "no frame with a large enough vehicle box"})
                for p in picks:
                    work[p.frame].append((t.track_id, p.bbox))
        else:
            n = reader.frame_count or 0
            frames = list(range(0, n, max(1, cfg.untracked_frame_stride)))[:cfg.max_untracked_frames]
            for f in frames:
                work[f].append((None, None))
            log.info("No tracks supplied: scanning %d frames at full-frame scope, plates stay unassociated", len(frames))
        stats["frames_planned"] = len(work)

        for frame_idx in sorted(work):
            img = reader.read_frame(frame_idx)
            if img is None:
                stats["frames_unreadable"] += 1
                res.skipped.append({"frame": frame_idx, "reason": "frame could not be read"})
                log.warning("Frame %d could not be read; skipped", frame_idx)
                continue
            stats["frames_read"] += 1
            ts = frame_idx / fps
            H, W = img.shape[:2]
            detections: List[Tuple[Any, Optional[int], Optional[BBox]]] = []   # (PlateDetection, track_id, vehicle_bbox)
            try:
                if trackset and cfg.detection_scope == "vehicle_crop":
                    for tid, vb in work[frame_idx]:
                        x1, y1, x2, y2 = pad_bbox(vb, cfg.vehicle_crop_padding, W, H)
                        if x2 - x1 < 8 or y2 - y1 < 8:
                            continue
                        stats["vehicles_scanned"] += 1
                        for d in self.detector.detect(img[y1:y2, x1:x2], (x1, y1), cfg.max_plates_per_vehicle):
                            detections.append((d, tid, vb))
                else:
                    vehicles = by_frame_all.get(frame_idx, [])
                    for d in self.detector.detect(img):
                        tid = associate_plate_to_vehicle(d.bbox, vehicles, cfg.association_min_overlap) if vehicles else None
                        vb = next((b for i, b in vehicles if i == tid), None) if tid is not None else None
                        detections.append((d, tid, vb))
            except ExtractionError as exc:
                log.warning("Plate detection failed on frame %d: %s", frame_idx, exc)
                res.skipped.append({"frame": frame_idx, "reason": f"detection error: {exc}"})
                continue
            if not detections:
                stats["frames_without_plates"] += 1

            for det, tid, vb in detections:
                stats["plates_detected"] += 1
                px1, py1, px2, py2 = pad_bbox(det.bbox, cfg.plate_padding, W, H)
                crop = img[py1:py2, px1:px2]
                if crop.size == 0:
                    stats["rejected_empty_crop"] += 1
                    continue
                q = assess_plate_quality(crop, cfg)
                if not q["ok"]:
                    stats["rejected_quality"] += 1
                    res.skipped.append({"frame": frame_idx, "track_id": tid, "reason": "plate quality: " + ",".join(q["reject_reasons"])})
                    log.debug("frame %d track %s plate rejected: %s", frame_idx, tid, q["reject_reasons"])
                    continue
                try:
                    reading = self.ocr.read(crop)
                except ExtractionError as exc:
                    stats["ocr_errors"] += 1
                    res.skipped.append({"frame": frame_idx, "track_id": tid, "reason": f"ocr error: {exc}"})
                    continue
                if reading is None:
                    stats["ocr_no_valid_text"] += 1
                    res.skipped.append({"frame": frame_idx, "track_id": tid, "reason": "no valid plate text"})
                    continue
                obs = PlateObservation(frame_idx, ts, reading.text, reading.confidence, det.bbox, vb,
                                       det.confidence, q, reading.variant, crop.copy() if cfg.save_crops else None)
                agg.add(obs, tid, track_class.get(tid))
                stats["readings"] += 1

        stats["dropped_low_confidence"] = agg.dropped_low_confidence
        res.records = agg.finalize()
        if cfg.save_crops and output_dir is not None:
            self._save_crops(res.records, Path(output_dir))
        stats["plates_stored"] = len(res.records)
        res.stats = dict(stats)
        log.info("Plate recognition: %s", res.stats)
        return res

    @staticmethod
    def _save_crops(records: List[PlateRecord], out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in records:
            crop = getattr(r, "_best_crop", None)
            if crop is None:
                continue
            path = out_dir / f"{r.plate_id}_f{r.best_frame}.jpg"
            if cv2.imwrite(str(path), crop):
                r.crop_path = str(path)
            r._best_crop = None  # type: ignore[attr-defined]