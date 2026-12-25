"""Upload validation and storage: extension, size, container signature, decodability, duplicate detection."""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, BinaryIO, Dict, Tuple

from .config import VIDEO_TYPES, AgentSettings
from .exceptions import InvalidUploadError
from .video_store import VideoRecord, VideoStore


def looks_like_video(head: bytes, ext: str) -> bool:
    """Cheap container-signature check so a text file renamed to .mp4 is rejected immediately."""
    if ext in (".mp4", ".mov", ".m4v"):
        return len(head) >= 12 and head[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip", b"pnot")
    if ext in (".mkv", ".webm"):
        return head[:4] == b"\x1a\x45\xdf\xa3"
    if ext == ".avi":
        return head[:4] == b"RIFF" and head[8:12] == b"AVI "
    return True


def probe_video(path: Path) -> Dict[str, Any]:
    """Open with OpenCV and read basic facts; raises InvalidUploadError if it cannot be decoded."""
    try:
        import cv2
    except ImportError:                                   # no OpenCV in this environment: skip the decode check
        return {}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise InvalidUploadError("The file could not be opened as a video (corrupt or unsupported codec)")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
        if not ok or fps <= 0 or w <= 0 or h <= 0:
            raise InvalidUploadError("The file does not contain a readable video stream")
        return {"fps": fps, "frame_count": frames, "width": w, "height": h,
                "duration_sec": round(frames / fps, 3) if frames else None}
    finally:
        cap.release()


def ingest_upload(stream: BinaryIO, filename: str, store: VideoStore, settings: AgentSettings,
                  video_type: str = "auto") -> Tuple[VideoRecord, bool]:
    """Validate and store an uploaded video. Returns (record, duplicate). Never leaves partial files behind."""
    up = settings.upload
    ext = Path(filename or "").suffix.lower()
    if ext not in up.allowed_extensions:
        raise InvalidUploadError(f"Unsupported file type '{ext or '(none)'}'. Allowed: {', '.join(up.allowed_extensions)}",
                                 status_code=415)
    if video_type not in VIDEO_TYPES:
        raise InvalidUploadError(f"video_type must be one of {list(VIDEO_TYPES)}")

    tmp = store.incoming / f"{os.getpid()}_{id(stream)}{ext}.part"
    limit = up.max_size_mb * 1024 * 1024
    sha, size, head = hashlib.sha256(), 0, b""
    try:
        with open(tmp, "wb") as out:
            while True:
                chunk = stream.read(up.chunk_size)
                if not chunk:
                    break
                if size == 0:
                    head = chunk[:64]
                size += len(chunk)
                if size > limit:
                    raise InvalidUploadError(f"File is larger than the {up.max_size_mb} MB limit", status_code=413)
                sha.update(chunk)
                out.write(chunk)
        if size == 0:
            raise InvalidUploadError("The uploaded file is empty")
        if not looks_like_video(head, ext):
            raise InvalidUploadError(f"The file content does not look like a {ext} video")

        digest = sha.hexdigest()
        existing = store.find_by_hash(digest)
        if existing is not None:                           # same bytes already uploaded: do not store / process again
            tmp.unlink(missing_ok=True)
            return existing, True

        info = probe_video(tmp)
        rec = VideoRecord(video_id=store.make_video_id(filename), original_filename=Path(filename).name[:255],
                          extension=ext, size_bytes=size, sha256=digest, video_type_requested=video_type,
                          video_info=info)
        dest = store.video_path(rec)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(dest))
        store.add(rec)
        return rec, False
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise