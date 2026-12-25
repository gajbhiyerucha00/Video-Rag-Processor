"""Phase 9: serve the stored video file and a thumbnail to the browser player."""
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(tags=["media"])

_ID = re.compile(r"^[\w.\-]+$")                       # blocks path traversal like ../
_VIDEO_EXT = {".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
              ".avi": "video/x-msvideo", ".webm": "video/webm"}


def _roots() -> list:
    """Folders searched for videos. Override with VIDEO_STORAGE_DIR (separate several with ';')."""
    env = os.environ.get("VIDEO_STORAGE_DIR")
    names = env.split(os.pathsep) if env else ["processed_videos", "uploads", "video_store", "data"]
    return [Path(n) for n in names if Path(n).is_dir()]


def _check(video_id: str) -> None:
    if not _ID.match(video_id):
        raise HTTPException(status_code=400, detail="Invalid video id")


@router.get("/videos/{video_id}/file")
def video_file(video_id: str):
    _check(video_id)
    roots = _roots()
    for root in roots:
        for path in root.rglob(f"{video_id}.*"):          # e.g. <root>/<id>.mp4 or <root>/<id>/<id>.mp4
            if path.is_file() and path.suffix.lower() in _VIDEO_EXT:
                return FileResponse(path, media_type=_VIDEO_EXT[path.suffix.lower()])
    searched = ", ".join(str(r) for r in roots) or "no storage folder found"
    raise HTTPException(status_code=404,
                        detail=f"Video file not found (searched: {searched}). Set VIDEO_STORAGE_DIR.")


@router.get("/videos/{video_id}/thumbnail")
def video_thumbnail(video_id: str):
    _check(video_id)
    for root in _roots():
        frames_dir = root / video_id / "frames"
        if frames_dir.is_dir():
            frames = sorted(frames_dir.glob("*.jpg"))
            if frames:
                return FileResponse(frames[len(frames) // 4], media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="No thumbnail yet")