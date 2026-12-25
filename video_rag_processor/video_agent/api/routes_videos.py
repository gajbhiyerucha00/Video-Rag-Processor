"""POST /upload, GET /videos, GET /videos/{id}, POST /videos/{id}/process"""
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Path, Query, Response, UploadFile

from ..service import VideoAgentService
from .deps import get_service
from .schemas import (VIDEO_ID_PATTERN, ErrorResponse, UploadResponse, VideoDetail, VideoList, VideoSummary)

router = APIRouter(tags=["videos"])
ERRORS = {400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
          415: {"model": ErrorResponse}}


@router.post("/upload", response_model=UploadResponse, status_code=201, responses=ERRORS,
             summary="Upload a video and start processing")
def upload(response: Response, file: UploadFile = File(..., description="mp4 / mov / avi / mkv / webm / m4v"),
           video_type: str = Form("auto", description="auto | lecture | cctv | general"),
           process: Optional[bool] = Form(None, description="Start processing now (default: server setting)"),
           service: VideoAgentService = Depends(get_service)):
    summary, duplicate, started = service.upload(file.file, file.filename or "", video_type, process)
    if duplicate:
        response.status_code = 200
        msg = "This exact file was uploaded before; reusing the existing video (nothing reprocessed)."
        if started:
            msg += " Processing was restarted because the previous attempt had not finished."
    else:
        msg = "Upload accepted; processing started." if started else "Upload accepted; processing not started."
    return UploadResponse(video=summary, duplicate=duplicate, processing_started=started, message=msg)


@router.get("/videos", response_model=VideoList, summary="List uploaded videos")
def list_videos(status: Optional[str] = Query(None, description="uploaded | processing | completed | failed"),
                service: VideoAgentService = Depends(get_service)):
    videos = service.list_videos(status)
    return VideoList(count=len(videos), videos=videos)


@router.get("/videos/{video_id}", response_model=VideoDetail, responses=ERRORS,
            summary="Video details, processing status and available data")
def get_video(video_id: str = Path(..., pattern=VIDEO_ID_PATTERN), service: VideoAgentService = Depends(get_service)):
    return service.get_video(video_id)


@router.post("/videos/{video_id}/process", response_model=UploadResponse, status_code=202, responses=ERRORS,
             summary="(Re)start processing; finished stages are reused unless force=true")
def process_video(video_id: str = Path(..., pattern=VIDEO_ID_PATTERN), force: bool = Query(False),
                  service: VideoAgentService = Depends(get_service)):
    summary, started = service.process_video(video_id, force)
    return UploadResponse(video=summary, processing_started=started,
                          message="Processing started." if started else "Already processing.")