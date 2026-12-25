"""Data models shared by every stage: Evidence -> VideoSegment -> RAGAnswer."""
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from video_processor.utils import seconds_to_timestamp   # reuse the Phase 1 HH:MM:SS formatter


class Modality(str, Enum):
    VISUAL = "visual"
    TRANSCRIPT = "transcript"
    OCR = "ocr"
    EVENT = "event"
    OBJECT = "object"


@dataclass(slots=True)
class Evidence:
    """
    One retrieved piece of evidence on the video timeline (seconds from the start of the video).

    `relevance` is calibrated to 0..1 by the retriever that knows its own scoring space, so it can be
    compared across modalities. `raw_score` stays in that retriever's own space (CLIP cosine, text
    cosine, keyword coverage, ...) and must never be compared across modalities.
    """
    video_id: str
    modality: Modality
    start_sec: float
    end_sec: float
    relevance: float
    raw_score: float = 0.0
    text: str = ""
    frame_filename: Optional[str] = None
    frame_index: Optional[int] = None
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def dedupe_key(self) -> Tuple:
        return (self.video_id, self.modality.value, round(self.start_sec, 2), round(self.end_sec, 2),
                self.frame_filename or "", " ".join(self.text.lower().split()))

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id, "modality": self.modality.value,
            "start_sec": round(self.start_sec, 3), "end_sec": round(self.end_sec, 3),
            "start_timestamp": seconds_to_timestamp(self.start_sec),
            "end_timestamp": seconds_to_timestamp(self.end_sec),
            "relevance": round(self.relevance, 4), "raw_score": round(self.raw_score, 4),
            "text": self.text, "frame_filename": self.frame_filename, "frame_index": self.frame_index,
            "source": self.source, "metadata": self.metadata,
        }


@dataclass(slots=True)
class FrameRef:
    video_id: str
    frame_filename: str
    frame_index: Optional[int]
    timestamp_sec: float
    relevance: float

    def to_dict(self) -> dict:
        return {"video_id": self.video_id, "frame_filename": self.frame_filename,
                "frame_index": self.frame_index, "timestamp_sec": round(self.timestamp_sec, 3),
                "timestamp": seconds_to_timestamp(self.timestamp_sec), "relevance": round(self.relevance, 4)}


@dataclass
class VideoSegment:
    """A time window of one video that groups temporally related evidence."""
    video_id: str
    start_sec: float
    end_sec: float
    score: float
    evidence: List[Evidence]
    frames: List[FrameRef] = field(default_factory=list)
    segment_id: str = ""

    @property
    def start_timestamp(self) -> str:
        return seconds_to_timestamp(self.start_sec)

    @property
    def end_timestamp(self) -> str:
        return seconds_to_timestamp(self.end_sec)

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    @property
    def modalities(self) -> List[str]:
        return sorted({e.modality.value for e in self.evidence})

    def items(self, modality: Modality) -> List[Evidence]:
        """Evidence of one modality in chronological order, without repeated identical text."""
        out, seen = [], set()
        for e in sorted((e for e in self.evidence if e.modality is modality), key=lambda e: (e.start_sec, e.end_sec)):
            key = (e.text.strip().lower(), round(e.start_sec, 1))
            if key not in seen:
                seen.add(key)
                out.append(e)
        return out

    def text_of(self, modality: Modality) -> str:
        return " ".join(e.text.strip() for e in self.items(modality) if e.text.strip())

    def to_dict(self, include_evidence: bool = True) -> dict:
        data = {
            "segment_id": self.segment_id, "video_id": self.video_id,
            "start_sec": round(self.start_sec, 3), "end_sec": round(self.end_sec, 3),
            "start_timestamp": self.start_timestamp, "end_timestamp": self.end_timestamp,
            "duration_sec": round(self.duration_sec, 3), "score": round(self.score, 4),
            "modalities": self.modalities, "frames": [f.to_dict() for f in self.frames],
            "transcript_text": self.text_of(Modality.TRANSCRIPT), "ocr_text": self.text_of(Modality.OCR),
            "events": [e.text for e in self.items(Modality.EVENT)],
            "objects": [e.text for e in self.items(Modality.OBJECT)],
        }
        if include_evidence:
            data["evidence"] = [e.to_dict() for e in self.evidence]
        return data


@dataclass
class Citation:
    segment_id: str
    start_sec: float
    end_sec: Optional[float]
    raw: str
    valid: bool
    reason: str = ""


@dataclass
class RAGAnswer:
    query: str
    video_ids: Optional[List[str]]
    answer: str
    sufficient_evidence: bool
    grounded: bool
    citations: List[Citation]
    segments: List[VideoSegment]
    warnings: List[str] = field(default_factory=list)
    llm: Dict[str, Any] = field(default_factory=dict)
    timings_sec: Dict[str, float] = field(default_factory=dict)
    routing: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "query": self.query, "video_ids": self.video_ids, "answer": self.answer,
            "sufficient_evidence": self.sufficient_evidence, "grounded": self.grounded,
            "citations": [{"segment_id": c.segment_id, "timestamp": c.raw, "start_sec": c.start_sec,
                           "end_sec": c.end_sec, "valid": c.valid, "reason": c.reason} for c in self.citations],
            "segments": [s.to_dict() for s in self.segments],
            "warnings": self.warnings, "llm": self.llm, "timings_sec": self.timings_sec, "routing": self.routing,
        }


def short_id(*parts: Any) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:8]