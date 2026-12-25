"""Configuration for the Video-RAG module (dataclasses, validated, loadable from JSON)."""
import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .exceptions import ConfigurationError

MODALITY_NAMES = ("visual", "transcript", "ocr", "event", "object")
LLM_PROVIDERS = ("none", "anthropic", "openai")
ROUTING_MODES = ("auto", "strict", "all")


@dataclass
class ModalityConfig:
    enabled: bool = True
    weight: float = 1.0              # importance of this modality when scoring a segment
    top_k: int = 15                  # evidence items kept per modality
    min_relevance: float = 0.25      # calibrated relevance (0..1) below which evidence is dropped
    pad_before_sec: float = 2.0      # context added before a match when building a segment
    pad_after_sec: float = 2.0
    offset_sec: float = 0.0          # timeline correction for this modality (e.g. audio running late)


def default_modalities() -> Dict[str, ModalityConfig]:
    return {
        "visual": ModalityConfig(weight=1.0, top_k=15, min_relevance=0.15),
        "transcript": ModalityConfig(weight=1.0, pad_before_sec=0.5, pad_after_sec=0.5),
        "ocr": ModalityConfig(weight=0.9, top_k=10, pad_before_sec=2.0, pad_after_sec=3.0),
        "event": ModalityConfig(weight=1.0),
        "object": ModalityConfig(weight=0.6, top_k=10, min_relevance=0.3, pad_before_sec=0.0, pad_after_sec=0.0),
    }


@dataclass
class SegmentConfig:
    merge_gap_sec: float = 4.0       # evidence closer than this is merged into one segment
    max_segment_sec: float = 30.0    # no segment is longer than this
    min_segment_sec: float = 4.0     # very short matches are widened to at least this
    max_segments: int = 5            # segments returned / sent to the model
    min_segment_score: float = 0.3   # weaker segments count as "no evidence"
    max_frames_per_segment: int = 3


@dataclass
class LLMConfig:
    provider: str = "none"           # "none" (extractive answer, no model) | "anthropic" | "openai"
    model: str = ""
    api_key: Optional[str] = None    # or set the environment variable below
    api_key_env: Optional[str] = None            # default: ANTHROPIC_API_KEY / OPENAI_API_KEY
    base_url: Optional[str] = None   # e.g. http://localhost:11434/v1 for a local OpenAI-compatible server
    max_tokens: int = 800
    temperature: Optional[float] = None          # omitted from the request when None
    timeout_sec: float = 60.0
    max_retries: int = 3
    send_images: bool = True
    max_images: int = 6              # frames sent to the model, across all segments
    image_max_side: int = 768
    jpeg_quality: int = 85
    max_chars_per_segment: int = 1500
    fallback_to_extractive: bool = True          # if the model call fails, still return the evidence


@dataclass
class VisualConfig:
    enabled: bool = True
    model_type: str = "clip"         # must match the model the frames were indexed with
    model_name: Optional[str] = None
    device: str = "auto"
    qdrant_path: str = "qdrant_storage"
    collection_name: str = "video_frames"
    floor: float = 0.18              # raw cosine mapped to relevance 0 (CLIP-B/32 text-image similarity)
    ceil: float = 0.32               # raw cosine mapped to relevance 1; calibrate for SigLIP / other models


@dataclass
class SourceConfig:
    """A JSON file with timestamped items for one modality (transcript, OCR text or events)."""
    modality: str
    path_template: str               # "{root}" = processed_videos_root, "{video_id}" = the video folder
    items_key: Optional[str] = "segments"        # dotted path to the list inside the JSON (None = top-level list)
    start_key: str = "start"
    end_key: Optional[str] = "end"
    time_key: Optional[str] = None   # single-timestamp items (e.g. OCR on a frame)
    text_keys: List[str] = field(default_factory=lambda: ["text"])
    label_key: Optional[str] = None  # e.g. the event type ("left_turn")
    extra_keys: List[str] = field(default_factory=list)
    unit: str = "s"                  # "s" or "ms"
    enabled: bool = True


def default_sources() -> List[SourceConfig]:
    # Whisper-style transcript layout. Edit/add sources to match your Phase 3 / Phase 5 output files.
    return [SourceConfig(modality="transcript", path_template="{root}/{video_id}/transcript/transcript.json")]


@dataclass
class RAGConfig:
    processed_videos_root: str = "processed_videos"
    routing_mode: str = "auto"       # auto: boost the likely modalities | strict: only those | all: no routing
    on_ungrounded: str = "flag"      # flag: return the answer with warnings | fallback: use the extractive answer
    modalities: Dict[str, ModalityConfig] = field(default_factory=default_modalities)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    sources: List[SourceConfig] = field(default_factory=default_sources)
    tracking_path_template: Optional[str] = "{root}/{video_id}/tracking/tracking_summary.json"
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        def need(ok: bool, msg: str) -> None:
            if not ok:
                raise ConfigurationError(msg)

        need(self.routing_mode in ROUTING_MODES, f"routing_mode must be one of {ROUTING_MODES}")
        need(self.on_ungrounded in ("flag", "fallback"), "on_ungrounded must be 'flag' or 'fallback'")
        need(set(self.modalities) <= set(MODALITY_NAMES), f"unknown modality in {sorted(self.modalities)}")
        for name in MODALITY_NAMES:
            need(name in self.modalities, f"modalities is missing '{name}'")
            m = self.modalities[name]
            need(m.weight >= 0 and m.top_k >= 1, f"{name}: weight must be >= 0 and top_k >= 1")
            need(0 <= m.min_relevance <= 1, f"{name}: min_relevance must be in [0, 1]")
            need(m.pad_before_sec >= 0 and m.pad_after_sec >= 0, f"{name}: padding must be >= 0")
        s = self.segment
        need(s.merge_gap_sec >= 0 and s.min_segment_sec > 0, "segment gaps/durations must be positive")
        need(s.max_segment_sec >= s.min_segment_sec, "max_segment_sec must be >= min_segment_sec")
        need(s.max_segments >= 1 and s.max_frames_per_segment >= 0, "max_segments must be >= 1")
        need(0 <= s.min_segment_score <= 1, "min_segment_score must be in [0, 1]")
        l = self.llm
        need(l.provider in LLM_PROVIDERS, f"llm.provider must be one of {LLM_PROVIDERS}")
        need(l.max_tokens > 0 and l.timeout_sec > 0 and l.max_retries >= 0, "invalid llm limits")
        need(l.max_images >= 0 and l.image_max_side > 0, "invalid llm image limits")
        need(self.visual.ceil > self.visual.floor, "visual.ceil must be greater than visual.floor")
        for src in self.sources:
            need(src.modality in ("transcript", "ocr", "event"),
                 f"source modality must be transcript, ocr or event, got {src.modality!r}")
            need(src.unit in ("s", "ms"), "source unit must be 's' or 'ms'")

    # ---- loading ----
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGConfig":
        data = dict(data)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ConfigurationError(f"Unknown config keys: {sorted(unknown)}")
        if "modalities" in data:
            merged = default_modalities()
            for name, values in data.pop("modalities").items():
                if name not in merged:
                    raise ConfigurationError(f"Unknown modality '{name}'")
                merged[name] = _build(ModalityConfig, values, merged[name])
            data["modalities"] = merged
        for key, kind in (("segment", SegmentConfig), ("llm", LLMConfig), ("visual", VisualConfig)):
            if key in data:
                data[key] = _build(kind, data[key])
        if "sources" in data:
            data["sources"] = [_build(SourceConfig, s) for s in data["sources"]]
        return cls(**data)

    @classmethod
    def load(cls, path: str) -> "RAGConfig":
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(f"Could not read config file {path!r}: {exc}") from exc


def _build(kind, values: Dict[str, Any], base=None):
    unknown = set(values) - {f.name for f in fields(kind)}
    if unknown:
        raise ConfigurationError(f"Unknown keys for {kind.__name__}: {sorted(unknown)}")
    return replace(base, **values) if base is not None else kind(**values)