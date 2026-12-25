"""The contract between Phase 8 (agent/API) and Phase 7 (VideoRAGPipeline).

Phase 8 talks to *anything* that implements ``VideoRAGBackend``. Three implementations exist:

* ``Phase7Adapter``  wraps the real ``VideoRAGPipeline`` (imported lazily; method names and argument names are
  discovered, and the result is normalised, so small differences in Phase 7's API do not break Phase 8).
* ``MockVideoRAG``   (mock_rag.py) a clearly-labelled stand-in used until Phase 7 is connected.
* anything else you write that has the methods below.

RECOMMENDED shape for Phase 7's return value (everything optional, aliases are accepted - see the *_KEYS tuples):

    {"answer": str,
     "segments": [{"video_id", "start_time", "end_time", "score", "text", "modalities"}],
     "evidence": [{"type", "video_id", "timestamp", "text", "score", "source", "frame_number", "track_id"}],
     "confidence": float, "insufficient_evidence": bool}
"""
from __future__ import annotations

import importlib
import inspect
import logging
import re
import threading
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Protocol, runtime_checkable

from .config import Phase7Config
from .exceptions import BackendError, BackendUnavailableError
from .models import SOURCES, Evidence, RAGRequest, RAGResult, Segment

log = logging.getLogger("video_agent.rag")


@runtime_checkable
class VideoRAGBackend(Protocol):
    name: str
    is_mock: bool

    def answer(self, request: RAGRequest) -> RAGResult: ...
    def search(self, request: RAGRequest) -> RAGResult: ...
    def status(self) -> Dict[str, Any]: ...
    # optional: def index_video(self, video_id: str) -> bool


# --------------------------------------------------------------------------- #
# Normalisation of whatever Phase 7 returns
# --------------------------------------------------------------------------- #
START_KEYS = ("start_time", "start", "start_sec", "start_seconds", "start_time_sec", "timestamp_seconds",
              "timestamp_sec", "timestamp", "time")
END_KEYS = ("end_time", "end", "end_sec", "end_seconds", "end_time_sec")
VIDEO_KEYS = ("video_id", "video_name", "video")
SCORE_KEYS = ("score", "similarity", "relevance", "confidence")
TEXT_KEYS = ("text", "transcript_text", "caption", "content", "summary", "description")
TYPE_KEYS = ("type", "modality", "source_type", "kind", "source")
ANSWER_KEYS = ("answer", "generated_answer", "response", "result_text", "text")
SEGMENT_KEYS = ("segments", "video_segments", "moments", "clips", "results")
EVIDENCE_KEYS = ("evidence", "supporting_evidence", "citations", "contexts", "context", "hits", "sources")

_TYPE_ALIASES = {
    "audio": "transcript", "asr": "transcript", "speech": "transcript", "transcription": "transcript",
    "frame": "visual", "frames": "visual", "image": "visual", "clip": "visual", "siglip": "visual", "visual": "visual",
    "ocr": "lecture_text", "slide": "lecture_text", "slides": "lecture_text", "whiteboard": "lecture_text",
    "lecture_text": "lecture_text", "license_plate": "plate", "plate": "plate", "plates": "plate",
    "detection": "object", "detections": "object", "object": "object", "objects": "object", "track": "object",
    "event": "event", "events": "event", "trajectory": "trajectory", "trajectories": "trajectory",
}


def _get(obj: Any, names: Iterable[str], default: Any = None) -> Any:
    for n in names:
        v = obj.get(n) if isinstance(obj, Mapping) else getattr(obj, n, None)
        if v is not None:
            return v
    return default


def _num(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)", s)
        if m:
            return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _as_list(v: Any) -> List[Any]:
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def canonical_type(t: Any) -> str:
    s = str(t or "other").strip().lower().replace(" ", "_").replace("-", "_")
    return _TYPE_ALIASES.get(s, s)


def _segment(item: Any, default_video: Optional[str]) -> Optional[Segment]:
    start = _num(_get(item, START_KEYS))
    if start is None:
        return None
    end = _num(_get(item, END_KEYS))
    mods = [canonical_type(m) for m in _as_list(_get(item, ("modalities", "modality", "sources", "type")))]
    return Segment(video_id=str(_get(item, VIDEO_KEYS, default_video or "")), start_time=start,
                   end_time=end if end is not None and end >= start else start,
                   score=_num(_get(item, SCORE_KEYS)), text=str(_get(item, TEXT_KEYS, "") or ""),
                   modalities=mods)


def _evidence(item: Any, default_video: Optional[str]) -> Optional[Evidence]:
    if isinstance(item, str):
        return Evidence(type="other", video_id=default_video or "", text=item)
    ts = _num(_get(item, ("timestamp", "timestamp_seconds", "timestamp_sec", "time", "start_time", "start")))
    text = str(_get(item, TEXT_KEYS, "") or "")
    if ts is None and not text:
        return None
    frame = _get(item, ("frame_number", "frame_index", "frame"))
    track = _get(item, ("track_id",))
    return Evidence(type=canonical_type(_get(item, TYPE_KEYS)), video_id=str(_get(item, VIDEO_KEYS, default_video or "")),
                    timestamp=ts, text=text, end_timestamp=_num(_get(item, END_KEYS)), score=_num(_get(item, SCORE_KEYS)),
                    source=(str(_get(item, ("source_id", "record_id", "source_path", "path", "file"))) if
                            _get(item, ("source_id", "record_id", "source_path", "path", "file")) is not None else None),
                    frame_number=int(frame) if isinstance(frame, (int, float)) and not isinstance(frame, bool) else None,
                    track_id=int(track) if isinstance(track, (int, float)) and not isinstance(track, bool) else None)


def normalize_rag_result(raw: Any, default_video_id: Optional[str], backend: str, mock: bool = False) -> RAGResult:
    """Convert dict / object / string output of Phase 7 into a RAGResult. Never raises on odd shapes."""
    if isinstance(raw, RAGResult):
        raw.backend = raw.backend or backend
        return raw
    res = RAGResult(backend=backend, mock=mock)
    if raw is None:
        return res
    if isinstance(raw, str):
        res.answer = raw
        return res
    res.answer = _get(raw, ANSWER_KEYS)
    if res.answer is not None:
        res.answer = str(res.answer)
    for item in _as_list(_get(raw, SEGMENT_KEYS)):
        seg = _segment(item, default_video_id)
        if seg:
            res.segments.append(seg)
        else:
            res.warnings.append("ignored a segment without a start time")
    for item in _as_list(_get(raw, EVIDENCE_KEYS)):
        ev = _evidence(item, default_video_id)
        if ev:
            res.evidence.append(ev)
    if not res.segments:                                   # only bare timestamps given
        for t in _as_list(_get(raw, ("timestamps", "timestamp"))):
            n = _num(t if not isinstance(t, (dict, Mapping)) else _get(t, START_KEYS))
            if n is not None:
                res.segments.append(Segment(video_id=default_video_id or "", start_time=n, end_time=n))
    res.confidence = _num(_get(raw, ("confidence", "answer_confidence")))
    flag = _get(raw, ("insufficient_evidence", "insufficient", "no_evidence"))
    res.insufficient_evidence = bool(flag) if flag is not None else False
    return res


# --------------------------------------------------------------------------- #
# Adapter around the real VideoRAGPipeline
# --------------------------------------------------------------------------- #
_PARAM_MAP = {
    "query": ("query", "question", "text", "q", "prompt"),
    "video_id": ("video_id", "video_name", "video"),
    "video_ids": ("video_ids", "video_names", "videos"),
    "top_k": ("top_k", "k", "limit", "n_results", "num_results"),
    "sources": ("sources", "modalities", "tools"),
    "event_types": ("event_types",),
    "category": ("category", "query_type", "query_category"),
    "hints": ("hints", "options", "context"),
}


class Phase7Adapter:
    name = "phase7"
    is_mock = False

    def __init__(self, pipeline: Any, cfg: Optional[Phase7Config] = None):
        self.pipeline = pipeline
        self.cfg = cfg or Phase7Config()
        self._lock = threading.Lock() if self.cfg.serialize_calls else None

    # ---- discovery --------------------------------------------------- #
    def _method(self, names: Iterable[str]):
        for n in names:
            m = getattr(self.pipeline, n, None)
            if callable(m):
                return n, m
        return None, None

    def _build_kwargs(self, method, req: RAGRequest) -> Dict[str, Any]:
        sig = inspect.signature(method)
        values = {"query": req.query, "video_id": req.video_id,
                  "video_ids": [req.video_id] if req.video_id else None,
                  "top_k": req.top_k, "sources": req.sources, "event_types": req.event_types,
                  "category": req.category, "hints": req.hints or None}
        kwargs: Dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            for logical, aliases in _PARAM_MAP.items():
                if pname in aliases:
                    v = values[logical]
                    if v is not None or (param.default is inspect.Parameter.empty and logical.startswith("video")):
                        kwargs[pname] = v
                    break
        if not any(p in kwargs for p in _PARAM_MAP["query"]):
            first = next(iter(sig.parameters.values()), None)
            if first is not None and first.name in ("request", "req", "payload", "params"):
                return {first.name: req}
            raise BackendError(f"Cannot map arguments onto Phase 7 method {method.__name__}{sig}. "
                               "Give it a 'query' parameter (and optionally video_id/top_k/sources).")
        missing = [p.name for p in sig.parameters.values() if p.default is inspect.Parameter.empty
                   and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name not in kwargs]
        if missing:
            raise BackendError(f"Phase 7 method {method.__name__} needs arguments Phase 8 cannot supply: {missing}")
        return kwargs

    def _invoke(self, names, req: RAGRequest) -> Any:
        name, method = self._method(names)
        if method is None:
            return None, None
        kwargs = self._build_kwargs(method, req)
        try:
            if self._lock:
                with self._lock:
                    return name, method(**kwargs)
            return name, method(**kwargs)
        except BackendError:
            raise
        except Exception as exc:
            log.exception("Phase 7 call %s failed", name)
            raise BackendError(f"Phase 7 pipeline failed in {name}(): {type(exc).__name__}: {exc}") from exc

    # ---- public API -------------------------------------------------- #
    def answer(self, request: RAGRequest) -> RAGResult:
        name, raw = self._invoke(self.cfg.answer_methods, request)
        if name is None:
            raise BackendUnavailableError(f"Phase 7 pipeline has none of the methods {self.cfg.answer_methods}")
        return normalize_rag_result(raw, request.video_id, self.name)

    def search(self, request: RAGRequest) -> RAGResult:
        name, raw = self._invoke(self.cfg.search_methods, request)
        if name is None:                                   # no separate retrieval API: reuse answer(), drop the text
            res = self.answer(request)
            res.answer = None
            res.warnings.append("Phase 7 has no search method; used its answer method and dropped the generated text")
            return res
        res = normalize_rag_result(raw, request.video_id, self.name)
        res.answer = None
        return res

    def index_video(self, video_id: str) -> bool:
        name, method = self._method(self.cfg.index_methods)
        if method is None:
            return False
        method(video_id) if "video_id" not in inspect.signature(method).parameters else method(video_id=video_id)
        return True

    def status(self) -> Dict[str, Any]:
        return {"name": self.name, "mock": False, "available": True, "class": type(self.pipeline).__name__}


# --------------------------------------------------------------------------- #
def load_backend(cfg: Phase7Config, paths=None) -> VideoRAGBackend:
    """Create the backend according to ``phase7.backend`` (auto | phase7 | mock)."""
    from .mock_rag import MockVideoRAG

    if cfg.backend == "mock":
        return MockVideoRAG(paths)
    try:
        return Phase7Adapter(_instantiate(cfg), cfg)
    except Exception as exc:
        if cfg.backend == "phase7":
            raise BackendUnavailableError(f"Phase 7 VideoRAGPipeline is not available: {exc}") from exc
        log.warning("Phase 7 not available (%s) - using the MOCK backend. Answers are NOT produced by Phase 7.", exc)
        backend = MockVideoRAG(paths)
        backend.unavailable_reason = str(exc)
        return backend



def _instantiate(cfg: Phase7Config) -> Any:
    """Initialize Phase 7 using its project factory when available."""

    modules = [cfg.module] if cfg.module else list(cfg.candidate_modules)
    last: Optional[Exception] = None

    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)

            klass = getattr(mod, cfg.class_name, None)

            if klass is None:
                last = AttributeError(
                    f"module '{mod_name}' has no '{cfg.class_name}'"
                )
                continue

            # Special handling for the real Phase 7 VideoRAGPipeline.
            if (
                cfg.class_name == "VideoRAGPipeline"
                and mod_name.startswith("video_rag")
            ):
                from video_rag import RAGConfig

                # Load the actual Phase 7 configuration.
                config_path = cfg.init_kwargs.get(
                    "config_path",
                    "phase7_config.json"
                )

                rag_config = RAGConfig.load(config_path)

                # Build all configured retrieval sources.
                pipeline = klass.from_project(rag_config)

                log.info(
                    "Phase 7 initialized using from_project() "
                    "with config: %s",
                    config_path
                )

                return pipeline

            # Preserve normal initialization for other backends.
            return klass(**cfg.init_kwargs)

        except Exception as exc:
            last = exc
            log.exception(
                "Could not initialize Phase 7 module %s",
                mod_name
            )

    raise ImportError(
        f"Cannot initialize {cfg.class_name} from {modules}: {last}"
    )
