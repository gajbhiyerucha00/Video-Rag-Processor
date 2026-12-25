"""AdvancedExtractionPipeline - orchestrates Phase 5 for one video.

Modes
  cctv     movement analysis + event detection + license plates   (needs a tracks file)
  lecture  slide / whiteboard OCR                                  (needs only the video)
  all      everything
  auto     cctv if --tracks is given, otherwise lecture

Every stage is isolated: a failure is logged, recorded in extraction_summary.json,
and the remaining stages still run.

CLI:  python -m advanced_extraction.processor VIDEO [--tracks tracks.json] [--mode cctv]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import PipelineConfig
from .event_detector import EventDetector
from .exceptions import (ConfigError, ExtractionError, ModelLoadError, OCREngineUnavailableError,
                         PlateModelNotFoundError, TrackDataError)
from .metadata_manager import MetadataManager
from .movement_analyzer import MovementAnalyzer
from .track_loader import TrackSet, load_tracks
from .utils import VideoReader, get_logger, resolve_device, sanitize_video_id, setup_logging

log = get_logger("pipeline")


@dataclass
class ExtractionResult:
    video_id: str
    mode: str
    output_dir: str
    modules: Dict[str, bool]
    events: List[Any] = field(default_factory=list)
    plates: List[Any] = field(default_factory=list)
    lecture_segments: List[Any] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)


class AdvancedExtractionPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.cfg = config or PipelineConfig()
        self.cfg.validate()
        setup_logging(self.cfg.log_level, self.cfg.log_file)
        self.device = resolve_device(self.cfg.device)
        log.info("Advanced extraction pipeline ready (device=%s)", self.device)

    # ------------------------------------------------------------------ #
    def process_video(self, video_path: str | Path, tracks_path: Optional[str | Path] = None,
                      video_metadata_path: Optional[str | Path] = None, video_id: Optional[str] = None,
                      mode: Optional[str] = None) -> ExtractionResult:
        cfg = self.cfg
        t_all = time.perf_counter()
        mode = mode or cfg.mode
        if mode == "auto":
            mode = "cctv" if tracks_path else "lecture"
        modules = cfg.resolve_modules(mode)
        video_id = video_id or sanitize_video_id(video_path)
        mm = MetadataManager(cfg.storage, video_id)
        result = ExtractionResult(video_id, mode, str(mm.dir), modules)
        timings: Dict[str, float] = {}
        log.info("Processing %s | id=%s | mode=%s | modules=%s", video_path, video_id, mode, modules)

        def fail(stage: str, exc: Exception) -> None:
            log.error("Stage '%s' failed: %s", stage, exc, exc_info=not isinstance(exc, ExtractionError))
            result.errors.append({"stage": stage, "error_type": type(exc).__name__, "message": str(exc)})

        def skip(stage: str, reason: str) -> None:
            log.warning("Stage '%s' skipped: %s", stage, reason)
            result.skipped.append({"stage": stage, "reason": reason})

        # ---- video + source metadata --------------------------------- #
        reader: Optional[VideoReader] = None
        video_meta: Dict[str, Any] = {}
        try:
            reader = VideoReader(video_path)
            video_meta = reader.meta()
        except ExtractionError as exc:
            fail("open_video", exc)
        if video_metadata_path:
            try:
                video_meta["source_metadata"] = json.loads(Path(video_metadata_path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                skip("video_metadata", f"cannot read {video_metadata_path}: {exc}")

        # ---- tracks ---------------------------------------------------- #
        trackset: Optional[TrackSet] = None
        if tracks_path and (modules["movement"] or modules["plates"]):
            try:
                trackset = load_tracks(tracks_path, fps=reader.fps if reader else None, video_id=video_id)
                video_meta["tracks_source"] = {"path": str(tracks_path), **trackset.stats}
                if reader and trackset.fps and abs(trackset.fps - reader.fps) > 0.01:
                    log.warning("FPS mismatch: tracks %.3f vs video %.3f - timestamps come from the tracks file",
                                trackset.fps, reader.fps)
            except TrackDataError as exc:
                fail("load_tracks", exc)
        elif (modules["movement"]) and not tracks_path:
            skip("movement", "no tracks file supplied (run Phase 4 tracking first)")
            modules["movement"] = modules["events"] = False

        # ---- movement + events ---------------------------------------- #
        motions: List[Any] = []
        if modules["movement"] and trackset:
            t0 = time.perf_counter()
            try:
                analyzer = MovementAnalyzer(cfg.movement)
                motions = analyzer.analyze_tracks(trackset.tracks)
                mm.save_motion_summary([m.summary() for m in motions])
                if modules["events"]:
                    result.events = EventDetector(cfg.events).detect(motions, video_id)
            except Exception as exc:
                fail("movement_events", exc)
            timings["movement_events_s"] = time.perf_counter() - t0

        # ---- license plates -------------------------------------------- #
        plate_stats: Dict[str, Any] = {}
        if modules["plates"]:
            if reader is None:
                skip("plates", "video could not be opened")
            else:
                t0 = time.perf_counter()
                try:
                    from .plate_pipeline import PlateRecognitionPipeline
                    pp = PlateRecognitionPipeline(cfg.plates, self.device)
                    pr = pp.run(reader, trackset, video_id, mm.dir / cfg.plates.crops_subdir)
                    result.plates, plate_stats = pr.records, pr.stats
                    result.skipped += [{"stage": "plates", **s} for s in pr.skipped]
                except (PlateModelNotFoundError, OCREngineUnavailableError, ModelLoadError) as exc:
                    skip("plates", str(exc))
                except Exception as exc:
                    fail("plates", exc)
                timings["plates_s"] = time.perf_counter() - t0

        # ---- lecture OCR ------------------------------------------------ #
        lecture_frames: List[Any] = []
        lecture_stats: Dict[str, Any] = {}
        if modules["lecture"]:
            if reader is None:
                skip("lecture_ocr", "video could not be opened")
            else:
                t0 = time.perf_counter()
                try:
                    from .lecture_ocr import LectureOCR
                    lr = LectureOCR(cfg.lecture, self.device).process_video(reader, video_id)
                    result.lecture_segments, lecture_frames, lecture_stats = lr.segments, lr.frames, lr.stats
                    result.skipped += [{"stage": "lecture_ocr", **s} for s in lr.skipped]
                except OCREngineUnavailableError as exc:
                    skip("lecture_ocr", str(exc))
                except Exception as exc:
                    fail("lecture_ocr", exc)
                timings["lecture_ocr_s"] = time.perf_counter() - t0

        if reader:
            reader.close()

        # ---- save -------------------------------------------------------- #
        try:
            mm.save_video_metadata(video_meta)
            if modules["events"]:
                mm.save_events(result.events)
            if modules["plates"] and (result.plates or plate_stats):
                mm.save_plates(result.plates)
            if modules["lecture"] and (result.lecture_segments or lecture_stats):
                mm.save_lecture(result.lecture_segments, lecture_frames if cfg.lecture.save_frame_level else None)
            counts = Counter_events(result.events)
            result.summary = {
                "mode": mode, "modules_enabled": modules, "device": self.device,
                "counts": {"tracks": len(trackset.tracks) if trackset else 0, "events": len(result.events),
                           "events_by_type": counts, "plates": len(result.plates),
                           "lecture_segments": len(result.lecture_segments)},
                "plate_stats": plate_stats, "lecture_stats": lecture_stats,
                "timings_s": {**timings, "total_s": time.perf_counter() - t_all},
                "skipped": result.skipped[:500], "errors": result.errors,
                "config": cfg.to_dict(),
            }
            mm.save_summary(result.summary)
            records = mm.build_search_records(video_id, result.events, result.plates, result.lecture_segments)
            mm.save_search_records(records)
            if cfg.storage.write_consolidated:
                mm.save_consolidated(video_meta, result.events, result.plates, result.lecture_segments, result.summary)
        except Exception as exc:
            fail("save", exc)
        log.info("Done in %.1fs -> %s", time.perf_counter() - t_all, mm.dir)
        return result


def Counter_events(events) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for e in events:
        out[e.event_type] = out.get(e.event_type, 0) + 1
    return out


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="advanced_extraction", description="Phase 5 advanced extraction")
    p.add_argument("video", help="video file")
    p.add_argument("--tracks", help="Phase-4 tracking output (JSON / JSONL / CSV)")
    p.add_argument("--metadata", help="Phase-2 video metadata JSON (optional)")
    p.add_argument("--video-id")
    p.add_argument("--mode", choices=["auto", "cctv", "lecture", "all"])
    p.add_argument("--config", help="JSON config file")
    p.add_argument("--output-root")
    p.add_argument("--device", help="auto | cpu | cuda | cuda:0")
    p.add_argument("--plate-model", help="YOLO license-plate weights (.pt)")
    p.add_argument("--plate-ocr", choices=["easyocr", "paddleocr", "auto"])
    p.add_argument("--lecture-engine", choices=["auto", "paddleocr", "tesseract", "easyocr"])
    p.add_argument("--log-level")
    for name in ("movement", "events", "plates", "lecture"):
        p.add_argument(f"--{name}", dest=f"enable_{name}", action=argparse.BooleanOptionalAction, default=None,
                       help=f"force {name} on/off (default: follow mode)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = PipelineConfig.from_json(args.config) if args.config else PipelineConfig()
        if args.mode: cfg.mode = args.mode
        if args.output_root: cfg.storage.output_root = args.output_root
        if args.device: cfg.device = args.device
        if args.plate_model: cfg.plates.model_path = args.plate_model
        if args.plate_ocr: cfg.plates.ocr_engine = args.plate_ocr
        if args.lecture_engine: cfg.lecture.engine = args.lecture_engine
        if args.log_level: cfg.log_level = args.log_level
        for name in ("movement", "events", "plates", "lecture"):
            v = getattr(args, f"enable_{name}")
            if v is not None:
                setattr(cfg, "enable_lecture_ocr" if name == "lecture" else f"enable_{name}", v)
        pipeline = AdvancedExtractionPipeline(cfg)
        res = pipeline.process_video(args.video, args.tracks, args.metadata, args.video_id)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    c = res.summary.get("counts", {})
    print(f"\nvideo_id : {res.video_id}\nmode     : {res.mode}\noutput   : {res.output_dir}")
    print(f"events   : {c.get('events', 0)} {c.get('events_by_type', {})}")
    print(f"plates   : {c.get('plates', 0)}\nlecture  : {c.get('lecture_segments', 0)} segments")
    for e in res.errors:
        print(f"ERROR    : [{e['stage']}] {e['message']}")
    for s in res.skipped:
        if "stage" in s and "reason" in s and "frame" not in s and "track_id" not in s:
            print(f"skipped  : [{s['stage']}] {s['reason']}")
    return 1 if res.errors else 0


if __name__ == "__main__":
    sys.exit(main())