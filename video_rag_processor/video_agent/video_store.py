"""Organised on-disk storage + registry of uploaded videos.

    <storage_root>/<video_id>/<video_id>.<ext>     the uploaded file. Its stem equals video_id ON PURPOSE, so every
                                                   earlier phase (which names outputs after the file stem) writes
                                                   processed_videos/<video_id>/, audio_processed/<video_id>/, ...
    <storage_root>/<video_id>/record.json          status, stages, metadata
    <storage_root>/_incoming/                      temporary files while an upload is being received
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .exceptions import ProcessingError, VideoNotFoundError

VIDEO_STATUSES = ("uploaded", "processing", "completed", "failed")
_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class VideoRecord:
    video_id: str
    original_filename: str
    extension: str
    size_bytes: int
    sha256: str
    video_type_requested: str = "auto"
    video_type: Optional[str] = None           # lecture | cctv | general (resolved when processing starts)
    type_reason: Optional[str] = None
    status: str = "uploaded"
    created_at: str = field(default_factory=utcnow)
    updated_at: str = field(default_factory=utcnow)
    error: Optional[str] = None
    stages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    video_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VideoRecord":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class VideoStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.incoming = self.root / "_incoming"
        self.incoming.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._records: Dict[str, VideoRecord] = {}
        self._load()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        for rec_file in sorted(self.root.glob("*/record.json")):
            try:
                rec = VideoRecord.from_dict(json.loads(rec_file.read_text(encoding="utf-8")))
                self._records[rec.video_id] = rec
            except (OSError, ValueError, TypeError):
                continue                                   # a corrupt record must not stop the server

    def _save(self, rec: VideoRecord) -> None:
        d = self.root / rec.video_id
        d.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(d), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(rec.to_dict(), fh, indent=2)
            os.replace(tmp, d / "record.json")
        except Exception as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise ProcessingError(f"Cannot save record for {rec.video_id}: {exc}") from exc

    # ------------------------------------------------------------------ #
    @staticmethod
    def make_video_id(filename: str) -> str:
        stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(filename).stem).strip("_")[:40] or "video"
        return f"{stem}_{uuid.uuid4().hex[:8]}"

    def video_dir(self, video_id: str) -> Path:
        return self.root / video_id

    def video_path(self, rec: VideoRecord) -> Path:
        return self.root / rec.video_id / f"{rec.video_id}{rec.extension}"

    def add(self, rec: VideoRecord) -> VideoRecord:
        with self._lock:
            self._records[rec.video_id] = rec
            self._save(rec)
        return rec

    def get(self, video_id: str) -> Optional[VideoRecord]:
        return self._records.get(video_id) if _ID_RE.match(video_id or "") else None

    def require(self, video_id: str) -> VideoRecord:
        rec = self.get(video_id)
        if rec is None:
            raise VideoNotFoundError(f"Video '{video_id}' not found")
        return rec

    def all(self) -> List[VideoRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.created_at, reverse=True)

    def find_by_hash(self, sha256: str) -> Optional[VideoRecord]:
        with self._lock:
            return next((r for r in self._records.values() if r.sha256 == sha256), None)

    def update(self, video_id: str, **changes: Any) -> VideoRecord:
        with self._lock:
            rec = self.require(video_id)
            for k, v in changes.items():
                setattr(rec, k, v)
            rec.updated_at = utcnow()
            self._save(rec)
            return rec

    def set_stage(self, video_id: str, stage: str, **info: Any) -> None:
        with self._lock:
            rec = self.require(video_id)
            rec.stages[stage] = {**rec.stages.get(stage, {}), **info}
            rec.updated_at = utcnow()
            self._save(rec)