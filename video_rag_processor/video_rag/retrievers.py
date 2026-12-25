"""
Evidence retrievers. Each one searches ONE source in ITS OWN space and returns `Evidence` whose
`relevance` is calibrated to 0..1 by that retriever. Visual (CLIP/SigLIP), transcript (text embeddings)
and keyword scores are therefore never compared directly -- only their calibrated relevances are.
"""
import glob
import json
import logging
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .exceptions import RetrievalError, TimestampError
from .models import Evidence, Modality
from .timeline import parse_time

logger = logging.getLogger("video_rag.retrievers")
EmbedFn = Callable[[str], np.ndarray]


def calibrate(raw: float, floor: float, ceil: float) -> float:
    """Map a raw score from this retriever's own space onto 0..1 (below floor = 0, above ceil = 1)."""
    if ceil <= floor:
        raise ValueError("ceil must be greater than floor")
    return float(min(1.0, max(0.0, (raw - floor) / (ceil - floor))))


class EvidenceRetriever(ABC):
    modality: Modality
    name: str = ""

    @abstractmethod
    def retrieve(self, query: str, video_ids: Optional[Sequence[str]], top_k: int) -> List[Evidence]:
        """Evidence for `query`. video_ids None = every video this source knows about."""

    def available_videos(self) -> Optional[List[str]]:
        """Video ids this source has data for (None when unknown)."""
        return None


# ---------------------------------------------------------------------- #
# Helpers: finding per-video files, keyword matching
# ---------------------------------------------------------------------- #
def resolve_paths(template: str, video_ids: Optional[Sequence[str]]) -> Dict[str, Path]:
    """Map video id -> existing file for a path template containing '{video_id}'."""
    if video_ids is not None:
        paths = {v: Path(template.replace("{video_id}", v)) for v in video_ids}
        return {v: p for v, p in paths.items() if p.is_file()}
    parts = Path(template).as_posix().split("{video_id}")
    regex = re.compile("^" + "([^/]+)".join(re.escape(p) for p in parts) + "$")
    found = {}
    for hit in sorted(glob.glob(template.replace("{video_id}", "*"))):
        m = regex.match(Path(hit).as_posix())
        if m and Path(hit).is_file():
            found[m.group(1)] = Path(hit)
    return found


_STOP = frozenset((
    "a an the of in on at to for and or is are was were be been it its this that these those what which who whom "
    "how why when where do does did can could would should will about with from by as into than then so we you i "
    "me my our your they them their there here show find tell give any some video clip moment moments happen "
    "happens happened say says said mention mentions mentioned talk talks talking explain explains explained "
    "discuss discusses discussed please").split())


def _stem(token: str) -> str:
    for suffix, keep in (("ing", 4), ("ed", 4), ("s", 3)):
        if token.endswith(suffix) and len(token) - len(suffix) >= keep:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> List[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


class _KeywordIndex:
    """idf-weighted keyword coverage: share of the question's (rare-word-weighted) terms found in an item."""

    def __init__(self, docs: List[set]):
        self.n = len(docs)
        self.df = Counter(t for d in docs for t in d)

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def coverage(self, query_terms: set, doc: set) -> float:
        total = sum(self.idf(t) for t in query_terms)
        return sum(self.idf(t) for t in query_terms if t in doc) / total if total > 0 else 0.0


# ---------------------------------------------------------------------- #
# Visual: CLIP/SigLIP frame embeddings in the Phase 2 Qdrant collection
# ---------------------------------------------------------------------- #
class VisualRetriever(EvidenceRetriever):
    modality = Modality.VISUAL

    def __init__(self, searcher, embed_fn: EmbedFn, floor: float = 0.18, ceil: float = 0.32, name: str = "visual"):
        """searcher: vector_store.VideoSearcher; embed_fn: query text -> vector from the SAME image/text model."""
        self.searcher, self.embed_fn, self.floor, self.ceil, self.name = searcher, embed_fn, floor, ceil, name

    def retrieve(self, query, video_ids, top_k):
        vector = self.embed_fn(query)
        found: List[Evidence] = []
        for video in (list(video_ids) if video_ids else [None]):
            for hit in self.searcher.search(vector, top_k=top_k, video_name=video):
                if hit.get("timestamp_seconds") is None or not hit.get("video_name"):
                    continue
                t = float(hit["timestamp_seconds"])
                found.append(Evidence(
                    video_id=hit["video_name"], modality=self.modality, start_sec=t, end_sec=t,
                    relevance=calibrate(hit["score"], self.floor, self.ceil), raw_score=float(hit["score"]),
                    frame_filename=hit.get("frame_filename"), frame_index=hit.get("frame_number"),
                    source=self.name, metadata={"timestamp": hit.get("timestamp")}))
        return found


# ---------------------------------------------------------------------- #
# Text embeddings stored in Qdrant (transcript / OCR / events)
# ---------------------------------------------------------------------- #
@dataclass
class PayloadMapping:
    video_key: str = "video_name"
    start_key: Optional[str] = "start_sec"
    end_key: Optional[str] = "end_sec"
    time_key: Optional[str] = None           # single-timestamp payloads
    text_key: str = "text"
    frame_key: Optional[str] = None
    frame_index_key: Optional[str] = None
    unit: str = "s"
    extra_keys: Tuple[str, ...] = ()


class PayloadRetriever(EvidenceRetriever):
    """Semantic search over a Qdrant collection of TEXT embeddings (kept separate from the frame collection)."""

    def __init__(self, modality: Modality, client, collection: str, embed_fn: EmbedFn,
                 mapping: Optional[PayloadMapping] = None, floor: float = 0.3, ceil: float = 0.75,
                 name: Optional[str] = None):
        self.modality, self.client, self.collection, self.embed_fn = modality, client, collection, embed_fn
        self.mapping, self.floor, self.ceil = mapping or PayloadMapping(), floor, ceil
        self.name = name or f"{modality.value}-semantic"

    def retrieve(self, query, video_ids, top_k):
        from qdrant_client.http import models as qm
        mp = self.mapping
        vector = np.asarray(self.embed_fn(query), dtype=np.float32).reshape(-1).tolist()
        found: List[Evidence] = []
        for video in (list(video_ids) if video_ids else [None]):
            flt = qm.Filter(must=[qm.FieldCondition(key=mp.video_key, match=qm.MatchValue(value=video))]) if video else None
            try:
                points = self.client.query_points(collection_name=self.collection, query=vector, limit=top_k,
                                                  query_filter=flt, with_payload=True).points
            except Exception as exc:  # noqa: BLE001
                raise RetrievalError(f"Qdrant search in '{self.collection}' failed: {exc}") from exc
            for p in points:
                ev = self._to_evidence(p.payload or {}, float(p.score))
                if ev is not None:
                    found.append(ev)
        return found

    def _to_evidence(self, payload: dict, score: float) -> Optional[Evidence]:
        mp = self.mapping
        try:
            if mp.time_key and payload.get(mp.time_key) is not None:
                start = end = parse_time(payload[mp.time_key], mp.unit)
            else:
                start = parse_time(payload[mp.start_key], mp.unit)
                end = parse_time(payload[mp.end_key], mp.unit) if mp.end_key and payload.get(mp.end_key) is not None else start
        except (KeyError, TypeError, TimestampError):
            logger.debug("Skipping payload without usable timestamps: %s", payload)
            return None
        video = payload.get(mp.video_key)
        if not video:
            return None
        return Evidence(
            video_id=str(video), modality=self.modality, start_sec=start, end_sec=end,
            relevance=calibrate(score, self.floor, self.ceil), raw_score=score,
            text=str(payload.get(mp.text_key, "") or ""),
            frame_filename=payload.get(mp.frame_key) if mp.frame_key else None,
            frame_index=payload.get(mp.frame_index_key) if mp.frame_index_key else None,
            source=self.name, metadata={k: payload[k] for k in mp.extra_keys if k in payload})


# ---------------------------------------------------------------------- #
# Timestamped JSON files (transcripts, OCR results, events): keyword search, no embeddings needed
# ---------------------------------------------------------------------- #
@dataclass
class JsonMapping:
    items_key: Optional[str] = "segments"
    start_key: str = "start"
    end_key: Optional[str] = "end"
    time_key: Optional[str] = None
    text_keys: Tuple[str, ...] = ("text",)
    label_key: Optional[str] = None
    extra_keys: Tuple[str, ...] = ()
    unit: str = "s"


@dataclass
class _Item:
    start: float
    end: float
    text: str
    terms: set
    metadata: dict = field(default_factory=dict)


class JsonTimelineRetriever(EvidenceRetriever):
    """
    Keyword retrieval over a per-video JSON file. Works with Whisper-style transcripts by default
    ({"segments": [{"start", "end", "text"}]}); point it at other layouts with `JsonMapping`.
    """

    def __init__(self, modality: Modality, path_template: str, mapping: Optional[JsonMapping] = None,
                 name: Optional[str] = None):
        self.modality, self.path_template = modality, path_template
        self.mapping = mapping or JsonMapping()
        self.name = name or f"{modality.value}-keyword"
        self._cache: Dict[str, Tuple[List[_Item], _KeywordIndex]] = {}

    def available_videos(self) -> List[str]:
        return sorted(resolve_paths(self.path_template, None))

    def retrieve(self, query, video_ids, top_k):
        query_terms = set(tokenize(query))
        if not query_terms:
            return []
        found: List[Evidence] = []
        for video, path in resolve_paths(self.path_template, video_ids).items():
            items, index = self._load(video, path)
            scored = [(index.coverage(query_terms, it.terms), it) for it in items]
            for score, it in sorted(scored, key=lambda x: -x[0])[:top_k]:
                if score <= 0:
                    break
                found.append(Evidence(video_id=video, modality=self.modality, start_sec=it.start, end_sec=it.end,
                                      relevance=score, raw_score=score, text=it.text, source=self.name,
                                      metadata=dict(it.metadata)))
        return found

    def _load(self, video: str, path: Path):
        if video in self._cache:
            return self._cache[video]
        mp = self.mapping
        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
            for key in (mp.items_key.split(".") if mp.items_key else []):
                data = data[key]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RetrievalError(f"Cannot read {self.modality.value} data from {path}: {exc}") from exc
        if not isinstance(data, list):
            raise RetrievalError(f"{path}: expected a list at '{mp.items_key}', found {type(data).__name__}")
        items = [it for it in (self._parse_item(raw, i) for i, raw in enumerate(data)) if it]
        if len(items) < len(data):
            logger.warning("%s: skipped %d item(s) with missing/invalid timestamps", path, len(data) - len(items))
        self._cache[video] = (items, _KeywordIndex([it.terms for it in items]))
        return self._cache[video]

    def _parse_item(self, raw: Any, position: int) -> Optional[_Item]:
        mp = self.mapping
        if not isinstance(raw, dict):
            return None
        try:
            if mp.time_key and raw.get(mp.time_key) is not None:
                start = end = parse_time(raw[mp.time_key], mp.unit)
            else:
                start = parse_time(raw[mp.start_key], mp.unit)
                end = parse_time(raw[mp.end_key], mp.unit) if mp.end_key and raw.get(mp.end_key) is not None else start
        except (KeyError, TimestampError):
            return None
        text = " ".join(str(raw[k]).strip() for k in mp.text_keys if raw.get(k))
        label = str(raw.get(mp.label_key, "")).replace("_", " ") if mp.label_key else ""
        extras = {k: raw[k] for k in mp.extra_keys if k in raw}
        searchable = " ".join([text, label] + [str(v) for v in extras.values() if isinstance(v, (str, int))])
        metadata = {"item_index": position, **extras}
        if label:
            metadata["label"] = label
        return _Item(start, max(start, end), text or label, set(tokenize(searchable)), metadata)


# ---------------------------------------------------------------------- #
# Phase 4 object tracking output
# ---------------------------------------------------------------------- #
CLASS_WORDS = {
    "person": {"person", "people", "persons", "pedestrian", "pedestrians", "man", "men", "woman", "women", "human", "child", "walker"},
    "car": {"car", "cars", "vehicle", "vehicles", "sedan", "suv", "taxi"},
    "truck": {"truck", "trucks", "lorry", "vehicle", "vehicles"},
    "bus": {"bus", "buses", "vehicle", "vehicles"},
    "motorcycle": {"motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter", "vehicle", "vehicles"},
    "bicycle": {"bicycle", "bicycles", "bike", "bikes", "cyclist", "cyclists"},
}


class TrackingRetriever(EvidenceRetriever):
    """
    Object evidence from Phase 4 `tracking_summary.json`: when a car/person/... named in the question was
    on screen. A track's relevance is a prominence heuristic (longer-visible = more relevant), because an
    object being present is existence evidence, not a similarity score.
    """
    modality = Modality.OBJECT

    def __init__(self, path_template: str, class_words: Optional[Dict[str, set]] = None, name: str = "tracking",
                 full_prominence_sec: float = 10.0):
        self.path_template, self.class_words = path_template, class_words or CLASS_WORDS
        self.name, self.full_prominence_sec = name, full_prominence_sec

    def available_videos(self) -> List[str]:
        return sorted(resolve_paths(self.path_template, None))

    def retrieve(self, query, video_ids, top_k):
        words = set(re.findall(r"[a-z]+", query.lower()))
        wanted = {cls for cls, vocab in self.class_words.items() if words & vocab}
        if not wanted:
            return []
        found: List[Evidence] = []
        for video, path in resolve_paths(self.path_template, video_ids).items():
            try:
                tracks = json.loads(path.read_text(encoding="utf-8"))["tracks"]
            except (OSError, ValueError, KeyError) as exc:
                raise RetrievalError(f"Cannot read tracking data from {path}: {exc}") from exc
            for t in tracks:
                if t.get("class_name") not in wanted:
                    continue
                start, end = float(t["first_timestamp_sec"]), float(t["last_timestamp_sec"])
                prominence = min(1.0, (end - start) / self.full_prominence_sec)
                found.append(Evidence(
                    video_id=video, modality=self.modality, start_sec=start, end_sec=end,
                    relevance=0.5 + 0.5 * prominence, raw_score=end - start,
                    text=f"{t['class_name']} #{t['track_id']}", source=self.name,
                    metadata={k: t[k] for k in ("track_id", "class_name", "num_observations", "num_gaps",
                                                "start_center", "end_center", "path_length_px") if k in t}))
        return sorted(found, key=lambda e: (-e.relevance, e.start_sec))[:top_k]