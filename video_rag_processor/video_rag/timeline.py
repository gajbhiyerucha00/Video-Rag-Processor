"""Timeline alignment: one consistent clock (seconds from video start) for all modalities."""
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional

from .exceptions import TimestampError
from .models import Evidence

_CLOCK = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")


def parse_time(value, unit: str = "s") -> float:
    """
    Seconds from a number, a numeric string, or a clock string ("HH:MM:SS", "HH:MM:SS.mmm", "MM:SS").
    `unit` ("s" or "ms") applies only to plain numbers. Raises TimestampError for anything else.
    """
    if isinstance(value, bool):
        raise TimestampError(f"Invalid timestamp: {value!r}")
    scale = 1000.0 if unit == "ms" else 1.0
    if isinstance(value, (int, float)):
        seconds = float(value) / scale
    elif isinstance(value, str):
        text = value.strip()
        match = _CLOCK.match(text)
        if match:
            seconds = int(match.group(1) or 0) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
        else:
            try:
                seconds = float(text) / scale
            except ValueError as exc:
                raise TimestampError(f"Invalid timestamp: {value!r}") from exc
    else:
        raise TimestampError(f"Invalid timestamp type: {type(value).__name__}")
    if not math.isfinite(seconds) or seconds < 0:
        raise TimestampError(f"Timestamp must be a finite, non-negative time: {value!r}")
    return seconds


def frame_to_seconds(frame_index: int, fps: float) -> float:
    """Same convention as Phase 1/4: timestamp = frame_index / fps."""
    if fps <= 0:
        raise TimestampError(f"fps must be > 0, got {fps}")
    return frame_index / fps


@dataclass
class VideoInfo:
    duration_sec: Optional[float] = None
    fps: Optional[float] = None


class VideoCatalog:
    """Video durations/fps from the Phase 1 `<root>/<video_id>/metadata.json` (None if unavailable)."""

    def __init__(self, root: str):
        self.root = Path(root)
        self._cache: Dict[str, VideoInfo] = {}

    def info(self, video_id: str) -> VideoInfo:
        if video_id not in self._cache:
            info = VideoInfo()
            path = self.root / video_id / "metadata.json"
            try:
                meta = json.loads(path.read_text(encoding="utf-8")).get("video_metadata", {})
                info = VideoInfo(meta.get("duration_sec"), meta.get("fps"))
            except (OSError, ValueError):
                pass
            self._cache[video_id] = info
        return self._cache[video_id]


class TimelineAligner:
    """
    Puts evidence on the shared timeline: applies a per-modality offset (e.g. an audio track that runs
    1.5 s late), orders reversed spans, and clamps to the video length. The original times are kept in
    `metadata` whenever they change.
    """

    def __init__(self, offsets: Optional[Dict[str, float]] = None):
        self.offsets = dict(offsets or {})

    def align(self, ev: Evidence, duration_sec: Optional[float] = None) -> Optional[Evidence]:
        offset = self.offsets.get(ev.modality.value, 0.0)
        start, end = ev.start_sec + offset, ev.end_sec + offset
        if end < start:
            start, end = end, start
        start, end = max(0.0, start), max(0.0, end)
        if duration_sec is not None:
            if start > duration_sec:
                return None                      # evidence after the end of the video is invalid
            end = min(end, duration_sec)
        if (start, end) == (ev.start_sec, ev.end_sec):
            return ev
        metadata = dict(ev.metadata)
        metadata.setdefault("original_start_sec", ev.start_sec)
        metadata.setdefault("original_end_sec", ev.end_sec)
        return replace(ev, start_sec=start, end_sec=end, metadata=metadata)