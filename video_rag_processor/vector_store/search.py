"""Cosine-similarity search over the model-specific collections: visual frames,
transcript segments and events. Each searcher accepts filters (video, time range, objects)."""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import VectorStoreConfig
from .qdrant_store import QdrantStore
from .utils import setup_logger, l2_normalize

TimeRange = Tuple[Optional[float], Optional[float]]


class _BaseSearcher:
    def __init__(self, model_name: str, config: Optional[VectorStoreConfig] = None,
                 store: Optional[QdrantStore] = None):
        """model_name: the exact checkpoint used to embed BOTH the stored items and the query;
        it selects the collection to search."""
        if not model_name:
            raise ValueError("model_name is required (it selects the model-specific collection).")
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger(type(self).__name__, self.config.log_level)
        self.store = store or QdrantStore(self.config)
        self.model_name = model_name
        self.collection = self._collection()

    def _collection(self) -> str:
        raise NotImplementedError

    def _format(self, p: dict, score: float) -> dict:
        raise NotImplementedError

    @staticmethod
    def _overlap_ranges(time_range: Optional[TimeRange]) -> dict:
        """Items [start_sec, end_sec] that overlap the requested window."""
        if not time_range:
            return {}
        t0, t1 = time_range
        return {"start_sec": (None, t1), "end_sec": (t0, None)}

    def _run(self, query_embedding, top_k, video_name, flt, score_threshold) -> List[dict]:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q.size == 0 or not np.isfinite(q).all():
            raise ValueError("Query embedding is empty or contains NaN/Inf.")
        if not self.store.collection_exists(self.collection):
            raise ValueError(f"No index for model '{self.model_name}' (collection '{self.collection}'). "
                             f"Index data first.")
        expected = self.store.collection_dim(self.collection)
        if q.size != expected:
            raise ValueError(f"Query embedding has dim {q.size} but collection '{self.collection}' expects "
                             f"{expected}. Embed the query with '{self.model_name}'.")
        q = l2_normalize(q.reshape(1, -1))[0]
        hits = self.store.search(self.collection, q, top_k=top_k, video_name=video_name,
                                 flt=flt, score_threshold=score_threshold)
        return [self._format(h.payload or {}, round(float(h.score), 4)) for h in hits]


class VideoSearcher(_BaseSearcher):
    """Visual frames."""

    def _collection(self) -> str:
        return self.config.collection_for(self.model_name)

    def _format(self, p: dict, score: float) -> dict:
        return {"score": score, "timestamp_seconds": p.get("timestamp_seconds"), "timestamp": p.get("timestamp"),
                "frame_filename": p.get("frame_filename"), "video_name": p.get("video_name"),
                "frame_number": p.get("frame_number"), "objects": p.get("objects", [])}

    def search(self, query_embedding: np.ndarray, top_k: int = 5, video_name: Optional[str] = None,
               objects: Optional[Sequence[str]] = None, time_range: Optional[TimeRange] = None,
               score_threshold: Optional[float] = None) -> List[dict]:
        """objects: keep frames containing ANY of these classes. time_range: (start_sec, end_sec)."""
        flt = self.store.build_filter(
            match_any={"objects": list(objects)} if objects else None,
            ranges={"timestamp_seconds": time_range} if time_range else None)
        return self._run(query_embedding, top_k, video_name, flt, score_threshold)


class TranscriptSearcher(_BaseSearcher):
    """Transcript segments."""

    def _collection(self) -> str:
        return self.config.transcript_collection_for(self.model_name)

    def _format(self, p: dict, score: float) -> dict:
        return {"score": score, "video_name": p.get("video_name"), "segment_index": p.get("segment_index"),
                "start_sec": p.get("start_sec"), "end_sec": p.get("end_sec"),
                "timestamp": p.get("timestamp"), "text": p.get("text")}

    def search(self, query_embedding: np.ndarray, top_k: int = 5, video_name: Optional[str] = None,
               time_range: Optional[TimeRange] = None, score_threshold: Optional[float] = None) -> List[dict]:
        flt = self.store.build_filter(ranges=self._overlap_ranges(time_range))
        return self._run(query_embedding, top_k, video_name, flt, score_threshold)


class EventSearcher(_BaseSearcher):
    """Phase-5 events."""

    def _collection(self) -> str:
        return self.config.event_collection_for(self.model_name)

    def _format(self, p: dict, score: float) -> dict:
        return {"score": score, "video_name": p.get("video_name"), "event_id": p.get("event_id"),
                "event_type": p.get("event_type"), "description": p.get("description"),
                "start_sec": p.get("start_sec"), "end_sec": p.get("end_sec"), "timestamp": p.get("timestamp"),
                "objects": p.get("objects", []), "confidence": p.get("confidence"),
                "attributes": p.get("attributes", {})}

    def search(self, query_embedding: np.ndarray, top_k: int = 5, video_name: Optional[str] = None,
               event_types: Optional[Sequence[str]] = None, objects: Optional[Sequence[str]] = None,
               time_range: Optional[TimeRange] = None, score_threshold: Optional[float] = None) -> List[dict]:
        match_any = {}
        if event_types:
            match_any["event_type"] = list(event_types)
        if objects:
            match_any["objects"] = list(objects)
        flt = self.store.build_filter(match_any=match_any or None, ranges=self._overlap_ranges(time_range))
        return self._run(query_embedding, top_k, video_name, flt, score_threshold)


def search(query_embedding: np.ndarray, model_name: str, top_k: int = 5,
           config: Optional[VectorStoreConfig] = None, video_name: Optional[str] = None) -> List[dict]:
    """Convenience (unchanged): visual search(query_embedding, model_name, top_k=5)."""
    return VideoSearcher(model_name, config).search(query_embedding, top_k=top_k, video_name=video_name)