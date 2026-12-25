"""Request / response models (pydantic v2) for the HTTP API."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models import CATEGORIES, SOURCES

VIDEO_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000, description="Natural-language question about the video(s)")
    video_id: Optional[str] = Field(None, pattern=VIDEO_ID_PATTERN,
                                    description="Video to search. Omit to search every processed video.")
    top_k: int = Field(5, ge=1, le=50, description="Maximum number of results")
    sources: Optional[List[str]] = Field(None, description=f"Force retrieval sources, subset of {list(SOURCES)}")
    category: Optional[str] = Field(None, description=f"Skip classification, one of {list(CATEGORIES)}")

    @field_validator("query")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be blank")
        return v

    @field_validator("sources")
    @classmethod
    def _sources(cls, v):
        if v is not None:
            bad = [s for s in v if s not in SOURCES]
            if bad:
                raise ValueError(f"unknown sources {bad}; valid: {list(SOURCES)}")
        return v

    @field_validator("category")
    @classmethod
    def _category(cls, v):
        if v is not None and v not in CATEGORIES:
            raise ValueError(f"unknown category; valid: {list(CATEGORIES)}")
        return v


class TimestampOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    video_id: str = ""
    start_time: float
    end_time: float
    start_timestamp: Optional[str] = None
    end_timestamp: Optional[str] = None
    score: Optional[float] = None
    label: str = ""
    modalities: List[str] = []


class QueryResponse(BaseModel):
    """Same shape for /search and /ask. `answer` is null for /search."""
    model_config = ConfigDict(extra="allow")
    request_id: str
    query: str
    video_id: Optional[str] = None
    video_ids: List[str] = []
    mode: str
    status: str = Field(..., description="ok | insufficient_evidence | no_tools_available | backend_error")
    answer: Optional[str] = None
    category: str
    secondary_categories: List[str] = []
    classification: Dict[str, Any] = {}
    tools_used: List[str] = []
    tools_skipped: List[Dict[str, str]] = []
    timestamps: List[TimestampOut] = []
    segments: List[Dict[str, Any]] = []
    evidence: List[Dict[str, Any]] = []
    warnings: List[str] = []
    backend: Dict[str, Any] = {}
    trace: List[str] = []
    latency_ms: float = 0.0


class VideoSummary(BaseModel):
    model_config = ConfigDict(extra="allow")
    video_id: str
    filename: str
    status: str
    video_type: Optional[str] = None
    created_at: str
    updated_at: str
    duration_sec: Optional[float] = None
    error: Optional[str] = None
    progress: Dict[str, int] = {}


class VideoDetail(VideoSummary):
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    video_type_requested: Optional[str] = None
    type_reason: Optional[str] = None
    stages: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    video_info: Dict[str, Any] = {}
    artifacts: List[str] = []


class VideoList(BaseModel):
    count: int
    videos: List[VideoSummary]


class UploadResponse(BaseModel):
    video: VideoSummary
    duplicate: bool = Field(False, description="True if identical bytes were uploaded before; nothing was reprocessed")
    processing_started: bool = False
    message: str = ""


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: str
    version: str
    uptime_s: float
    services: Dict[str, Any]
    notes: List[str] = []


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorBody