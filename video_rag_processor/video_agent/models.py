"""Plain data classes shared by the agent, the Phase 7 interface and the API (no web framework needed)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

SOURCES = ("transcript", "visual", "object", "event", "trajectory", "plate", "lecture_text")
CATEGORIES = ("lecture_understanding", "object_tracking", "movement_analysis", "license_plate", "general_video_search")
STATUSES = ("ok", "insufficient_evidence", "no_tools_available", "backend_error")


def format_timestamp(seconds: Optional[float]) -> Optional[str]:
    if seconds is None:
        return None
    s = max(0.0, float(seconds))
    return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"


@dataclass
class Segment:
    video_id: str
    start_time: float
    end_time: float
    score: Optional[float] = None
    text: str = ""
    modalities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"video_id": self.video_id, "start_time": self.start_time, "end_time": self.end_time,
                "start_timestamp": format_timestamp(self.start_time), "end_timestamp": format_timestamp(self.end_time),
                "score": self.score, "text": self.text, "modalities": list(self.modalities)}


@dataclass
class Evidence:
    type: str                                  # one of SOURCES (or a backend-specific label)
    video_id: str
    timestamp: Optional[float] = None
    text: str = ""
    end_timestamp: Optional[float] = None
    score: Optional[float] = None
    source: Optional[str] = None               # file / record id the evidence came from
    frame_number: Optional[int] = None
    track_id: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["timestamp_formatted"] = format_timestamp(self.timestamp)
        return d


@dataclass
class RAGRequest:
    """What the agent sends to Phase 7."""
    query: str
    video_id: Optional[str] = None             # None = search every processed video
    mode: str = "answer"                       # "answer" | "search"
    top_k: int = 5
    sources: Optional[List[str]] = None        # modalities to search (subset of SOURCES)
    event_types: Optional[List[str]] = None    # e.g. ["left_turn"]; only a hint for movement queries
    category: Optional[str] = None             # one of CATEGORIES
    hints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResult:
    """What Phase 7 returns (after normalisation)."""
    answer: Optional[str] = None
    segments: List[Segment] = field(default_factory=list)
    evidence: List[Evidence] = field(default_factory=list)
    confidence: Optional[float] = None
    insufficient_evidence: bool = False
    backend: str = ""
    mock: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.segments and not self.evidence


@dataclass
class Classification:
    category: str
    secondary: List[str] = field(default_factory=list)
    confidence: float = 0.0
    method: str = "rules"                      # rules | llm | override
    matched: Dict[str, List[str]] = field(default_factory=dict)
    event_types: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoContext:
    """Facts about the target video(s) the agent needs for routing."""
    video_id: Optional[str]
    video_type: str = "general"                # lecture | cctv | general
    artifacts: set = field(default_factory=set)
    video_ids: List[str] = field(default_factory=list)


@dataclass
class AgentResponse:
    request_id: str
    query: str
    video_id: Optional[str]
    mode: str
    status: str
    answer: Optional[str]
    category: str
    secondary_categories: List[str] = field(default_factory=list)
    classification: Dict[str, Any] = field(default_factory=dict)
    tools_used: List[str] = field(default_factory=list)
    tools_skipped: List[Dict[str, str]] = field(default_factory=list)
    timestamps: List[Dict[str, Any]] = field(default_factory=list)
    segments: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    video_ids: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    backend: Dict[str, Any] = field(default_factory=dict)
    trace: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)