"""Load detection / tracking / trajectory output from Phase 4 into a common model.

Phase 4 output format is not fixed, so the loader accepts several layouts
(JSON, JSONL, CSV) and many key aliases:

1. Track-centric JSON:
   {"video_id": "...", "fps": 25, "tracks": [
       {"track_id": 3, "class_name": "car",
        "points": [{"frame": 12, "timestamp": 0.48, "bbox": [x1,y1,x2,y2], "confidence": 0.9}]}]}
2. Frame-centric JSON:
   {"fps": 25, "frames": [{"frame_index": 12, "timestamp": 0.48,
        "detections": [{"track_id": 3, "class_name": "car", "bbox": [...], "confidence": 0.9}]}]}
3. Flat rows (CSV / JSONL / JSON list) with columns such as
   frame,timestamp,track_id,class_name,x1,y1,x2,y2,confidence

Detections without a track id are ignored (they cannot be analysed as movement).
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .exceptions import TrackDataError
from .utils import BBox, bbox_diag, get_logger, sanitize_video_id

log = get_logger("track_loader")

_ALIASES = {
    "frame": ("frame", "frame_index", "frame_idx", "frame_number", "frame_id", "frame_no"),
    "time": ("timestamp", "timestamp_s", "timestamp_sec", "time", "time_s", "t", "seconds"),
    "track_id": ("track_id", "tracking_id", "tracker_id", "object_id", "id"),
    "cls": ("class_name", "class", "label", "cls_name", "object_class", "category", "name"),
    "conf": ("confidence", "conf", "score"),
    "bbox": ("bbox", "box", "xyxy", "bbox_xyxy", "bounding_box"),
}


def _first(d: Dict[str, Any], key: str) -> Any:
    for k in _ALIASES[key]:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _first_num(d: Dict[str, Any], key: str) -> Optional[float]:
    """First alias whose value parses as a number (skips e.g. a "00:01:02.5" string next to timestamp_sec)."""
    for k in _ALIASES[key]:
        if k in d:
            v = _num(d[k])
            if v is not None:
                return v
    return None


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


@dataclass
class TrackPoint:
    frame: int
    timestamp: float
    cx: float
    cy: float
    bbox: Optional[BBox] = None
    confidence: float = 1.0
    class_name: Optional[str] = None

    def ref_xy(self, mode: str = "center") -> Tuple[float, float]:
        if mode == "bottom_center" and self.bbox is not None:
            return (self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3]
        return self.cx, self.cy

    @property
    def diag(self) -> float:
        return bbox_diag(self.bbox) if self.bbox is not None else float("nan")

    def to_dict(self) -> Dict[str, Any]:
        return {"frame": self.frame, "timestamp": self.timestamp, "cx": self.cx, "cy": self.cy,
                "bbox": list(self.bbox) if self.bbox else None, "confidence": self.confidence}


@dataclass
class Track:
    track_id: int
    points: List[TrackPoint] = field(default_factory=list)
    object_class: str = "unknown"

    def finalize(self) -> None:
        """Sort, drop duplicate frames (keep most confident), vote the class."""
        best: Dict[int, TrackPoint] = {}
        for p in self.points:
            if p.frame not in best or p.confidence > best[p.frame].confidence:
                best[p.frame] = p
        self.points = sorted(best.values(), key=lambda p: p.frame)
        votes: Counter = Counter()
        for p in self.points:
            if p.class_name:
                votes[p.class_name] += max(p.confidence, 1e-3)
        if votes:
            self.object_class = votes.most_common(1)[0][0]

    @property
    def start_time(self) -> float:
        return self.points[0].timestamp

    @property
    def end_time(self) -> float:
        return self.points[-1].timestamp


@dataclass
class TrackSet:
    video_id: str
    fps: Optional[float]
    width: Optional[int]
    height: Optional[int]
    tracks: List[Track]
    source_path: Optional[str] = None
    stats: Dict[str, Any] = field(default_factory=dict)

    def vehicle_tracks(self, classes: Iterable[str]) -> List[Track]:
        wanted = {c.lower() for c in classes}
        return [t for t in self.tracks if t.object_class.lower() in wanted]


# --------------------------------------------------------------------------- #
def _parse_bbox(raw: Any, fmt: str) -> Optional[BBox]:
    if raw is None:
        return None
    try:
        if isinstance(raw, dict):
            if all(k in raw for k in ("x1", "y1", "x2", "y2")):
                vals = [raw["x1"], raw["y1"], raw["x2"], raw["y2"]]
                fmt = "xyxy"
            else:
                vals = [raw["x"], raw["y"], raw["w"], raw["h"]]
                fmt = "tlwh"
        else:
            vals = list(raw)
        a, b, c, d = (float(v) for v in vals[:4])
    except (KeyError, TypeError, ValueError):
        return None
    if fmt == "xywh":          # centre x, centre y, w, h
        a, b, c, d = a - c / 2, b - d / 2, a + c / 2, b + d / 2
    elif fmt == "tlwh":
        c, d = a + c, b + d
    if not all(math.isfinite(v) for v in (a, b, c, d)) or c <= a or d <= b:
        return None
    return (a, b, c, d)


def _point(raw: Dict[str, Any], fps: Optional[float], names: Any, fmt: str,
           frame_hint: Optional[int] = None, time_hint: Optional[float] = None
           ) -> Optional[Tuple[TrackPoint, Any, Optional[str]]]:
    frame = _first_num(raw, "frame")
    t = _first_num(raw, "time")
    frame = frame if frame is not None else frame_hint
    t = t if t is not None else time_hint
    if frame is None and t is not None and fps:
        frame = round(t * fps)
    if t is None and frame is not None and fps:
        t = frame / fps
    if frame is None or t is None:
        return None

    bbox_raw = _first(raw, "bbox")
    if bbox_raw is None and all(k in raw for k in ("x1", "y1", "x2", "y2")):
        bbox_raw = [raw["x1"], raw["y1"], raw["x2"], raw["y2"]]
        bbox_fmt = "xyxy"
    else:
        bbox_fmt = fmt
    bbox = _parse_bbox(bbox_raw, bbox_fmt)
    if bbox is not None:
        cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
    else:
        center = raw.get("center") or raw.get("centroid")
        if center is not None:
            cx, cy = _num(center[0]), _num(center[1])
        else:
            cx = _num(raw.get("cx", raw.get("center_x")))
            cy = _num(raw.get("cy", raw.get("center_y")))
        if cx is None or cy is None:
            return None

    cls = _first(raw, "cls")
    if cls is not None and _num(cls) is not None and not isinstance(cls, str) or (
            isinstance(cls, str) and cls.isdigit()):
        idx = int(float(cls))
        try:
            cls = names[idx] if isinstance(names, list) else names.get(idx, names.get(str(idx)))
        except (IndexError, AttributeError, TypeError, KeyError):
            cls = None
    conf = _num(_first(raw, "conf"))
    tp = TrackPoint(frame=int(frame), timestamp=float(t), cx=float(cx), cy=float(cy), bbox=bbox,
                    confidence=conf if conf is not None else 1.0,
                    class_name=str(cls) if cls not in (None, "") else None)
    return tp, _first(raw, "track_id"), tp.class_name


def _rows_to_trackset(rows: Iterable[Tuple[Any, Dict[str, Any], Optional[int], Optional[float]]],
                      fps, names, fmt, stats) -> Dict[int, Track]:
    tracks: Dict[int, Track] = {}
    for tid_hint, raw, fh, th in rows:
        res = _point(raw, fps, names, fmt, fh, th)
        if res is None:
            stats["skipped_points"] += 1
            continue
        tp, tid, _ = res
        tid = tid if tid is not None else tid_hint
        if tid is None or _num(tid) is None:
            stats["skipped_no_track_id"] += 1
            continue
        tid = int(float(tid))
        tracks.setdefault(tid, Track(track_id=tid)).points.append(tp)
    return tracks


def load_tracks(path: str | Path, fps: Optional[float] = None, bbox_format: str = "xyxy",
                video_id: Optional[str] = None) -> TrackSet:
    """Load tracks from JSON / JSONL / CSV. ``fps`` is needed only if the file has
    frame numbers without timestamps (or vice-versa) and does not state its own fps."""
    path = Path(path)
    if not path.exists():
        raise TrackDataError(f"Tracking file not found: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            with open(path, "r", encoding="utf-8-sig", newline="") as fh:
                data: Any = list(csv.DictReader(fh))
        elif suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as fh:
                data = [json.loads(line) for line in fh if line.strip()]
        else:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise TrackDataError(f"Cannot parse tracking file {path}: {exc}") from exc

    meta: Dict[str, Any] = data if isinstance(data, dict) else {}
    fps = _num(meta.get("fps")) or fps
    names = meta.get("class_names") or meta.get("names") or {}
    bbox_format = meta.get("bbox_format", bbox_format)
    stats = {"skipped_points": 0, "skipped_no_track_id": 0}

    def track_rows(track_list):
        for tr in track_list:
            tid = _first(tr, "track_id")
            tcls = _first(tr, "cls")
            pts = tr.get("points") or tr.get("trajectory") or tr.get("trajectory_points") or tr.get("detections") or []
            for p in pts:
                p = dict(p)
                if _first(p, "cls") is None and tcls is not None:
                    p["class_name"] = tcls
                yield tid, p, None, None

    def frame_rows(frames):
        for fr in frames:
            fh, th = _first_num(fr, "frame"), _first_num(fr, "time")
            for d in fr.get("detections") or fr.get("objects") or fr.get("tracks") or []:
                yield None, d, (int(fh) if fh is not None else None), th

    def flat_rows(rows):
        for r in rows:
            yield None, r, None, None

    if isinstance(data, dict) and "tracks" not in data and isinstance(data.get("trajectories"), (list, dict)):
        data = {**data, "tracks": data["trajectories"]}
    if isinstance(data, dict) and "tracks" in data:
        tl = data["tracks"]
        if isinstance(tl, dict):
            tl = [dict(v, track_id=v.get("track_id", k)) for k, v in tl.items()]
        built = _rows_to_trackset(track_rows(tl), fps, names, bbox_format, stats)
    elif isinstance(data, dict) and "frames" in data:
        built = _rows_to_trackset(frame_rows(data["frames"]), fps, names, bbox_format, stats)
    elif isinstance(data, dict) and isinstance(data.get("detections"), list):
        built = _rows_to_trackset(flat_rows(data["detections"]), fps, names, bbox_format, stats)
    elif isinstance(data, list) and data and isinstance(data[0], dict):
        if "points" in data[0] or "trajectory" in data[0]:
            built = _rows_to_trackset(track_rows(data), fps, names, bbox_format, stats)
        elif "detections" in data[0] or "objects" in data[0]:
            built = _rows_to_trackset(frame_rows(data), fps, names, bbox_format, stats)
        else:
            built = _rows_to_trackset(flat_rows(data), fps, names, bbox_format, stats)
    else:
        raise TrackDataError(f"Unrecognised tracking layout in {path}")

    tracks = []
    for t in built.values():
        t.finalize()
        if t.points:
            tracks.append(t)
    tracks.sort(key=lambda t: t.track_id)
    if not tracks:
        raise TrackDataError(f"No usable tracked detections found in {path}")
    if stats["skipped_points"] or stats["skipped_no_track_id"]:
        log.warning("Tracking file %s: skipped %d malformed points, %d detections without track id",
                    path.name, stats["skipped_points"], stats["skipped_no_track_id"])
    stats["n_tracks"] = len(tracks)
    stats["n_points"] = sum(len(t.points) for t in tracks)
    return TrackSet(
        video_id=str(video_id or meta.get("video_id") or sanitize_video_id(path)),
        fps=fps, width=meta.get("width"), height=meta.get("height"),
        tracks=tracks, source_path=str(path), stats=stats,
    )