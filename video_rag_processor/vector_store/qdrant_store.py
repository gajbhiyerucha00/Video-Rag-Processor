"""Thin wrapper around the Qdrant client. Every operation takes the target collection
explicitly, so one store can serve visual, transcript and event collections."""
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from .config import VectorStoreConfig
from .utils import setup_logger


class QdrantStoreError(Exception):
    pass


# Embedded ("local") Qdrant allows ONE client per folder. Sharing clients means an indexer
# and a searcher created separately don't fight over the lock.
_CLIENTS: Dict[tuple, QdrantClient] = {}
_CLIENTS_LOCK = threading.Lock()

_SCHEMAS = {"keyword": qmodels.PayloadSchemaType.KEYWORD,
            "float": qmodels.PayloadSchemaType.FLOAT,
            "integer": qmodels.PayloadSchemaType.INTEGER}


class QdrantStore:
    def __init__(self, config: Optional[VectorStoreConfig] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("QdrantStore", self.config.log_level)
        self.client = self._get_client()

    # ---- connection ----
    def _client_key(self) -> tuple:
        c = self.config
        if c.qdrant_mode == "local":
            return ("local", str(Path(c.local_path).resolve()))
        if c.qdrant_mode == "server":
            return ("server", c.host, c.port)
        return (c.qdrant_mode,)

    def _get_client(self) -> QdrantClient:
        if self.config.qdrant_mode == "memory":
            return self._connect()      # every in-memory store is isolated (tests rely on this)
        key = self._client_key()
        with _CLIENTS_LOCK:
            if key not in _CLIENTS:
                _CLIENTS[key] = self._connect()
            return _CLIENTS[key]

    @staticmethod
    def close_all() -> None:
        """Close every shared client (call at program exit or between tests)."""
        with _CLIENTS_LOCK:
            for c in _CLIENTS.values():
                try:
                    c.close()
                except Exception:
                    pass
            _CLIENTS.clear()

    def _connect(self) -> QdrantClient:
        mode = self.config.qdrant_mode
        if mode == "memory":
            self.logger.info("Using in-memory Qdrant (non-persistent).")
            return QdrantClient(":memory:")
        if mode == "local":
            self.logger.info("Connecting to local persistent Qdrant at '%s'.", self.config.local_path)
            return QdrantClient(path=self.config.local_path)
        if mode == "server":
            self.logger.info("Connecting to Qdrant server %s:%s.", self.config.host, self.config.port)
            return QdrantClient(host=self.config.host, port=self.config.port, prefer_grpc=self.config.prefer_grpc)
        raise QdrantStoreError(f"Unknown qdrant_mode {mode!r} (use 'local', 'server' or 'memory')")

    # ---- collections ----
    def collection_exists(self, collection: str) -> bool:
        return collection in [c.name for c in self.client.get_collections().collections]

    def collection_dim(self, collection: str) -> int:
        vectors = self.client.get_collection(collection).config.params.vectors
        if isinstance(vectors, qmodels.VectorParams):
            return int(vectors.size)
        raise QdrantStoreError(f"Collection '{collection}' uses named vectors; expected one unnamed vector.")

    def ensure_collection(self, collection: str, dim: int,
                          payload_indexes: Optional[Dict[str, str]] = None) -> None:
        """Create the collection only if absent, so new videos never wipe old ones."""
        if self.collection_exists(collection):
            existing = self.collection_dim(collection)
            if existing != dim:
                raise QdrantStoreError(
                    f"Collection '{collection}' has vector size {existing} but new embeddings have dim {dim}.")
            self.logger.info("Reusing collection '%s' (dim=%d).", collection, dim)
        else:
            distance = getattr(qmodels.Distance, self.config.distance_metric.upper())
            self.client.create_collection(collection_name=collection,
                                          vectors_config=qmodels.VectorParams(size=dim, distance=distance))
            self.logger.info("Created collection '%s' (dim=%d, %s).", collection, dim, self.config.distance_metric)
        self._ensure_payload_indexes(collection, payload_indexes)

    def _ensure_payload_indexes(self, collection: str, indexes: Optional[Dict[str, str]]) -> None:
        # Payload indexes only matter (and only work) on a server; local mode filters by scanning.
        if not indexes or self.config.qdrant_mode != "server":
            return
        for field, schema in indexes.items():
            try:
                self.client.create_payload_index(collection_name=collection, field_name=field,
                                                 field_schema=_SCHEMAS[schema])
            except Exception as exc:  # already exists / unsupported: not fatal
                self.logger.warning("Payload index '%s' on '%s' not created: %s", field, collection, exc)

    # ---- filters ----
    @staticmethod
    def build_filter(video_name: Optional[str] = None,
                     match_any: Optional[Dict[str, Sequence]] = None,
                     ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None
                     ) -> Optional[qmodels.Filter]:
        """AND of: video_name == x, field in {values} (works on list payloads too), lo <= field <= hi."""
        must = []
        if video_name:
            must.append(qmodels.FieldCondition(key="video_name", match=qmodels.MatchValue(value=video_name)))
        for key, values in (match_any or {}).items():
            vals = [v for v in (values or []) if v is not None]
            if vals:
                must.append(qmodels.FieldCondition(key=key, match=qmodels.MatchAny(any=vals)))
        for key, (lo, hi) in (ranges or {}).items():
            if lo is not None or hi is not None:
                must.append(qmodels.FieldCondition(key=key, range=qmodels.Range(gte=lo, lte=hi)))
        return qmodels.Filter(must=must) if must else None

    @staticmethod
    def _as_list(cond: Any) -> List[Any]:
        """Filter.must may be None, one condition or a list; always return a list."""
        if cond is None:
            return []
        return list(cond) if isinstance(cond, list) else [cond]

    @classmethod
    def _and(cls, a: Optional[qmodels.Filter], b: Optional[qmodels.Filter]) -> Optional[qmodels.Filter]:
        must = cls._as_list(a.must if a else None) + cls._as_list(b.must if b else None)
        return qmodels.Filter(must=must) if must else None

    @staticmethod
    def _video_filter(video_name: str) -> qmodels.Filter:
        return qmodels.Filter(must=[qmodels.FieldCondition(
            key="video_name", match=qmodels.MatchValue(value=video_name))])

    # ---- writes ----
    def upsert(self, collection: str, ids: Sequence[str], vectors: np.ndarray, payloads: Sequence[dict]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(ids) or len(ids) != len(payloads):
            raise QdrantStoreError(
                f"Upsert size mismatch: vectors {vectors.shape}, {len(ids)} ids, {len(payloads)} payloads.")
        if not np.isfinite(vectors).all():
            raise QdrantStoreError("Refusing to upsert vectors containing NaN/Inf.")
        points = [qmodels.PointStruct(id=ids[i], vector=vectors[i].tolist(), payload=payloads[i])
                  for i in range(len(ids))]
        self.client.upsert(collection_name=collection, points=points)

    def replace_video_points(self, collection: str, video_name: str, ids: Sequence[str],
                             vectors: np.ndarray, payloads: Sequence[dict],
                             batch_size: int = 128, reindex: bool = True) -> int:
        """Safe re-index: upsert new points FIRST, then delete stale ones. Returns #stale removed."""
        existing = self.get_point_ids(collection, video_name) if reindex else set()
        for s in range(0, len(ids), batch_size):
            e = min(s + batch_size, len(ids))
            self.upsert(collection, ids[s:e], vectors[s:e], payloads[s:e])
            self.logger.info("Indexed %d/%d points for '%s' in '%s'.", e, len(ids), video_name, collection)
        stale = existing - set(ids)
        if stale:
            self.delete_points(collection, sorted(stale))
            self.logger.info("Removed %d stale point(s) for '%s'.", len(stale), video_name)
        return len(stale)

    def set_payload(self, collection: str, point_id: str, payload: dict) -> None:
        """Merge fields into an existing point's payload (vector untouched)."""
        self.client.set_payload(collection_name=collection, payload=payload, points=[point_id])

    def get_point_ids(self, collection: str, video_name: str) -> Set[str]:
        """IDs of all points currently stored for one video."""
        if not self.collection_exists(collection):
            return set()
        found: Set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=collection, scroll_filter=self._video_filter(video_name),
                limit=256, offset=offset, with_payload=False, with_vectors=False)
            found.update(str(p.id) for p in points)
            if offset is None:
                break
        return found

    def scroll_payloads(self, collection: str, video_name: str) -> List[Tuple[str, dict]]:
        """(point_id, payload) for every point of one video."""
        if not self.collection_exists(collection):
            return []
        out: List[Tuple[str, dict]] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=collection, scroll_filter=self._video_filter(video_name),
                limit=256, offset=offset, with_payload=True, with_vectors=False)
            out.extend((str(p.id), p.payload or {}) for p in points)
            if offset is None:
                break
        return out

    def delete_points(self, collection: str, point_ids: Sequence[str]) -> None:
        if not point_ids:
            return
        self.client.delete(collection_name=collection,
                           points_selector=qmodels.PointIdsList(points=list(point_ids)))

    def delete_video(self, collection: str, video_name: str) -> None:
        if not self.collection_exists(collection):
            return
        self.client.delete(collection_name=collection,
                           points_selector=qmodels.FilterSelector(filter=self._video_filter(video_name)))

    # ---- reads ----
    def count(self, collection: str, video_name: Optional[str] = None,
              flt: Optional[qmodels.Filter] = None) -> int:
        if not self.collection_exists(collection):
            return 0
        f = self._and(self._video_filter(video_name) if video_name else None, flt)
        return self.client.count(collection_name=collection, count_filter=f, exact=True).count

    def search(self, collection: str, query_vector: np.ndarray, top_k: int = 5,
               video_name: Optional[str] = None, flt: Optional[qmodels.Filter] = None,
               score_threshold: Optional[float] = None) -> List:
        if not self.collection_exists(collection):
            raise QdrantStoreError(f"Collection '{collection}' does not exist. Index data with this model first.")
        f = self._and(self._video_filter(video_name) if video_name else None, flt)
        resp = self.client.query_points(
            collection_name=collection, query=np.asarray(query_vector, dtype=np.float32).tolist(),
            limit=top_k, query_filter=f, score_threshold=score_threshold, with_payload=True)
        return resp.points