"""Settings for the Phase 8 agent and API.

Load with ``AgentSettings.load()``: defaults -> optional JSON file (``VIDEO_AGENT_CONFIG`` env var or
explicit path) -> a few environment overrides. API keys are NEVER stored in the config: the config holds
only the *name* of the environment variable that contains the key.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .exceptions import ConfigurationError

VIDEO_TYPES = ("auto", "lecture", "cctv", "general")


@dataclass
class PathsConfig:
    project_root: str = "."                    # all relative paths below are resolved against this
    storage_root: str = "video_store"          # uploads + record.json per video
    processed_root: str = "processed_videos"   # Phase 1 / 2 / 4 outputs
    audio_root: str = "audio_processed"        # audio phase outputs
    advanced_root: str = "advanced_processed"  # Phase 5 outputs

    def resolve(self, name: str) -> Path:
        p = Path(getattr(self, name))
        return p if p.is_absolute() else Path(self.project_root).resolve() / p

    @property
    def root(self) -> Path:
        return Path(self.project_root).resolve()


@dataclass
class UploadConfig:
    max_size_mb: int = 2048
    allowed_extensions: List[str] = field(default_factory=lambda: [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"])
    chunk_size: int = 1024 * 1024


@dataclass
class PipelineSettings:
    auto_process: bool = True                  # start processing right after upload
    synchronous: bool = False                  # run processing inline (tests / debugging)
    max_workers: int = 1                       # heavy GPU stages: keep 1 unless you know better
    stage_timeout_s: int = 3 * 3600
    frame_interval_s: float = 1.0
    embedding_model_type: str = "clip"         # clip | siglip (must match what Phase 7 queries with)
    whisper_model: str = "small"
    tracker: str = "botsort"                   # bytetrack | botsort
    track_stride: int = 3
    device: str = "auto"
    plate_model: Optional[str] = None          # YOLO plate weights; None => plate stage disabled
    lecture_ocr_engine: str = "auto"
    # video_type -> ordered stage names
    stages: Dict[str, List[str]] = field(default_factory=lambda: {
        "lecture": ["frames", "embeddings", "vector_index", "audio", "advanced", "phase7_index"],
        "cctv": ["frames", "embeddings", "vector_index", "tracking", "advanced", "phase7_index"],
        "general": ["frames", "embeddings", "vector_index", "phase7_index"],
    })
    # stage name -> argv template (placeholders: {python} {video_path} {video_id} {processed_root} {audio_root}
    # {advanced_root} {tracks_path} {model_type} {whisper_model} {stride} {tracker} {interval} {device})
    commands: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class LLMConfig:
    provider: str = "none"                     # none | anthropic | openai_compatible
    model: str = ""                            # required when provider != none
    base_url: str = ""                         # openai_compatible only (e.g. http://localhost:11434/v1)
    api_key_env: str = ""                      # NAME of the env var holding the key
    timeout_s: float = 30.0
    max_tokens: int = 200
    classify_threshold: float = 0.6            # use the LLM only when rule confidence is below this


@dataclass
class Phase7Config:
    backend: str = "auto"                      # auto | phase7 | mock
    candidate_modules: List[str] = field(default_factory=lambda: ["video_rag", "temporal_rag", "video_rag_pipeline"])
    module: Optional[str] = None               # set to pin the module that exports the pipeline class
    class_name: str = "VideoRAGPipeline"
    init_kwargs: Dict[str, Any] = field(default_factory=dict)
    answer_methods: List[str] = field(default_factory=lambda: ["answer", "ask", "query", "run"])
    search_methods: List[str] = field(default_factory=lambda: ["search", "retrieve"])
    index_methods: List[str] = field(default_factory=lambda: ["index_video", "ingest_video", "index"])
    serialize_calls: bool = True               # one Phase 7 call at a time (GPU safety)
    default_top_k: int = 5


@dataclass
class AgentConfig:
    # enable / disable individual tools (all on by default)
    tools: Dict[str, bool] = field(default_factory=dict)
    check_artifacts: bool = True               # only offer tools whose data exists for the video
    fallback_on_empty: bool = True             # retry once with all available tools if nothing found
    fallback_on_error: bool = True
    min_confidence: float = 0.0                # backend confidence below this => insufficient_evidence
    max_timestamps: int = 10
    max_query_chars: int = 2000


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: List[str] = field(default_factory=list)
    log_level: str = "INFO"


@dataclass
class AgentSettings:
    paths: PathsConfig = field(default_factory=PathsConfig)
    upload: UploadConfig = field(default_factory=UploadConfig)
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    llm: LLMConfig = field(default_factory=LLMConfig)
    phase7: Phase7Config = field(default_factory=Phase7Config)
    agent: AgentConfig = field(default_factory=AgentConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        if self.phase7.backend not in ("auto", "phase7", "mock"):
            raise ConfigurationError("phase7.backend must be auto, phase7 or mock")
        if self.llm.provider not in ("none", "anthropic", "openai_compatible"):
            raise ConfigurationError("llm.provider must be none, anthropic or openai_compatible")
        if self.llm.provider != "none" and not self.llm.model:
            raise ConfigurationError("llm.model is required when llm.provider is set")
        if self.llm.provider == "openai_compatible" and not self.llm.base_url:
            raise ConfigurationError("llm.base_url is required for openai_compatible")
        for vt, names in self.pipeline.stages.items():
            if vt not in VIDEO_TYPES or vt == "auto":
                raise ConfigurationError(f"pipeline.stages has unknown video type '{vt}'")
            if not isinstance(names, list):
                raise ConfigurationError(f"pipeline.stages['{vt}'] must be a list")
        if self.upload.max_size_mb <= 0:
            raise ConfigurationError("upload.max_size_mb must be positive")

    def to_public_dict(self) -> Dict[str, Any]:
        """Config safe to show to clients: no secrets exist in it, but keep key *names* out anyway."""
        d = asdict(self)
        d["llm"].pop("api_key_env", None)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentSettings":
        data = dict(data or {})
        kinds = {"paths": PathsConfig, "upload": UploadConfig, "pipeline": PipelineSettings, "llm": LLMConfig,
                 "phase7": Phase7Config, "agent": AgentConfig, "server": ServerConfig}
        built = {}
        for name, klass in kinds.items():
            sub = dict(data.pop(name, {}) or {})
            unknown = set(sub) - {f.name for f in fields(klass)}
            if unknown:
                raise ConfigurationError(f"Unknown keys in '{name}': {sorted(unknown)}")
            built[name] = klass(**sub)
        if data:
            raise ConfigurationError(f"Unknown top-level config keys: {sorted(data)}")
        s = cls(**built)
        s.validate()
        return s

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "AgentSettings":
        path = path or os.environ.get("VIDEO_AGENT_CONFIG")
        data: Dict[str, Any] = {}
        if path:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigurationError(f"Cannot read config file {path}: {exc}") from exc
        s = cls.from_dict(data)
        env = os.environ
        if env.get("VIDEO_AGENT_STORAGE_ROOT"):
            s.paths.storage_root = env["VIDEO_AGENT_STORAGE_ROOT"]
        if env.get("VIDEO_AGENT_PROJECT_ROOT"):
            s.paths.project_root = env["VIDEO_AGENT_PROJECT_ROOT"]
        if env.get("VIDEO_AGENT_RAG_BACKEND"):
            s.phase7.backend = env["VIDEO_AGENT_RAG_BACKEND"]
        if env.get("VIDEO_AGENT_LLM_PROVIDER"):
            s.llm.provider = env["VIDEO_AGENT_LLM_PROVIDER"]
        s.validate()
        return s