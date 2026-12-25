"""Structured storage of extraction results (JSON / CSV / JSONL) for later retrieval modules.

Layout:  <output_root>/<video_id>/
    video_metadata.json
    motion_summary.json
    events.json / events.csv
    plates.json / plates.csv           (+ plate_crops/)
    lecture_text.json / lecture_text.csv / lecture_frames.jsonl
    search_records.jsonl               one text-ready record per event / plate / lecture segment
    advanced_extraction.json           everything in one file
    extraction_summary.json            counts, timings, skipped operations, errors
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import SCHEMA_VERSION, StorageConfig
from .exceptions import StorageError
from .utils import get_logger, to_jsonable, write_csv, write_json, write_jsonl

log = get_logger("metadata")

EVENT_COLUMNS = ["event_id", "video_id", "event_type", "track_id", "object_class", "start_time", "end_time",
                 "duration", "start_frame", "end_frame", "score", "angle_change_deg", "mean_speed_px_s",
                 "subtype", "start_bbox", "end_bbox"]
PLATE_COLUMNS = ["plate_id", "video_id", "track_id", "vehicle_class", "text", "confidence", "status", "associated",
                 "n_readings", "first_timestamp", "last_timestamp", "first_frame", "last_frame", "best_frame",
                 "best_timestamp", "plate_bbox", "vehicle_bbox", "crop_path"]
LECTURE_COLUMNS = ["segment_id", "video_id", "start_time", "end_time", "start_frame", "end_frame", "content_mode",
                   "engine", "mean_confidence", "n_lines", "n_frames_ocr", "text"]


def _d(x: Any) -> Dict[str, Any]:
    return x.to_dict() if hasattr(x, "to_dict") else dict(x)


class MetadataManager:
    def __init__(self, cfg: StorageConfig, video_id: str):
        self.cfg = cfg
        self.video_id = video_id
        self.dir = Path(cfg.output_root) / video_id
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(f"Cannot create output directory {self.dir}: {exc}") from exc

    # ------------------------------------------------------------------ #
    def _header(self, kind: str, items: List[Any]) -> Dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "kind": kind, "video_id": self.video_id,
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "count": len(items), "items": items}

    def _json(self, name: str, obj: Any) -> Path:
        path = self.dir / name
        write_json(path, obj, self.cfg.json_indent)
        return path

    # ------------------------------------------------------------------ #
    def save_video_metadata(self, meta: Dict[str, Any]) -> Path:
        return self._json("video_metadata.json", {"schema_version": SCHEMA_VERSION, "video_id": self.video_id, **meta})

    def save_motion_summary(self, summaries: List[Dict[str, Any]]) -> Path:
        return self._json("motion_summary.json", self._header("motion_summary", summaries))

    def save_events(self, events: List[Any]) -> List[Path]:
        rows = [_d(e) for e in events]
        paths = []
        if self.cfg.write_json:
            paths.append(self._json("events.json", self._header("events", rows)))
        if self.cfg.write_csv:
            flat = []
            for r in rows:
                a = r.get("attributes", {})
                bb = r.get("bboxes") or [{}]
                flat.append({**r, "angle_change_deg": a.get("angle_change_deg"), "mean_speed_px_s": a.get("mean_speed_px_s"),
                             "subtype": a.get("subtype"), "start_bbox": bb[0].get("bbox"), "end_bbox": bb[-1].get("bbox")})
            path = self.dir / "events.csv"
            write_csv(path, flat, EVENT_COLUMNS)
            paths.append(path)
        return paths

    def save_plates(self, plates: List[Any]) -> List[Path]:
        rows = [_d(p) for p in plates]
        paths = []
        if self.cfg.write_json:
            paths.append(self._json("plates.json", self._header("license_plates", rows)))
        if self.cfg.write_csv:
            path = self.dir / "plates.csv"
            write_csv(path, rows, PLATE_COLUMNS)
            paths.append(path)
        return paths

    def save_lecture(self, segments: List[Any], frames: Optional[List[Any]] = None) -> List[Path]:
        rows = [{"video_id": self.video_id, **_d(s)} for s in segments]
        paths = []
        if self.cfg.write_json:
            paths.append(self._json("lecture_text.json", self._header("lecture_text", rows)))
        if self.cfg.write_csv:
            path = self.dir / "lecture_text.csv"
            write_csv(path, rows, LECTURE_COLUMNS)
            paths.append(path)
        if frames is not None:
            path = self.dir / "lecture_frames.jsonl"
            write_jsonl(path, [{"video_id": self.video_id, **_d(f)} for f in frames])
            paths.append(path)
        return paths

    def save_summary(self, summary: Dict[str, Any]) -> Path:
        return self._json("extraction_summary.json", {"schema_version": SCHEMA_VERSION, "video_id": self.video_id, **summary})

    def save_consolidated(self, video_meta, events, plates, segments, summary) -> Path:
        return self._json("advanced_extraction.json", {
            "schema_version": SCHEMA_VERSION, "video_id": self.video_id, "video_metadata": video_meta,
            "events": [_d(e) for e in events], "license_plates": [_d(p) for p in plates],
            "lecture_text": [_d(s) for s in segments], "summary": summary})

    # ------------------------------------------------------------------ #
    @staticmethod
    def build_search_records(video_id: str, events, plates, segments) -> List[Dict[str, Any]]:
        """Plain-text records (built only from real extracted data) for embedding / retrieval."""
        recs: List[Dict[str, Any]] = []
        for e in map(_d, events):
            a = e.get("attributes", {})
            extra = f" ({a['angle_change_deg']:.0f} degrees)" if a.get("angle_change_deg") is not None else ""
            text = (f"{e['object_class']} (track {e['track_id']}) {e['event_type'].replace('_', ' ')}{extra} "
                    f"from {e['start_time']:.2f}s to {e['end_time']:.2f}s")
            recs.append({"record_type": "event", "record_id": e["event_id"], "video_id": video_id,
                         "start_time": e["start_time"], "end_time": e["end_time"],
                         "start_frame": e["start_frame"], "end_frame": e["end_frame"],
                         "track_id": e["track_id"], "event_type": e["event_type"], "text": text})
        for p in map(_d, plates):
            recs.append({"record_type": "license_plate", "record_id": p["plate_id"], "video_id": video_id,
                         "start_time": p["first_timestamp"], "end_time": p["last_timestamp"],
                         "start_frame": p["first_frame"], "end_frame": p["last_frame"],
                         "track_id": p["track_id"], "confidence": p["confidence"],
                         "text": f"license plate {p['text']} on {p.get('vehicle_class') or 'vehicle'}"
                                 f"{'' if p['track_id'] is None else ' (track %s)' % p['track_id']}"})
        for s in map(_d, segments):
            if s.get("text"):
                recs.append({"record_type": "lecture_text", "record_id": s["segment_id"], "video_id": video_id,
                             "start_time": s["start_time"], "end_time": s["end_time"],
                             "start_frame": s["start_frame"], "end_frame": s["end_frame"],
                             "confidence": s.get("mean_confidence"), "text": s["text"]})
        return recs

    def save_search_records(self, records: List[Dict[str, Any]]) -> Optional[Path]:
        if not self.cfg.write_search_records:
            return None
        path = self.dir / "search_records.jsonl"
        write_jsonl(path, records)
        return path