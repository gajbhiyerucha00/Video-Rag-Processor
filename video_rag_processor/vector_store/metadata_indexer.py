"""Object/event metadata storage (phases 4 and 5)."""
import json
from bisect import bisect_left
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .config import VectorStoreConfig, EVENT_PAYLOAD_INDEXES
from .indexer import IndexingValidationError, validate_embeddings
from .qdrant_store import QdrantStore
from .utils import setup_logger, make_event_id, l2_normalize, format_timestamp, first_of

_EVENT_PHRASES = {
    "stationary": "{c} stationary",
    "stopping": "{c} coming to a stop",
    "straight_movement": "{c} moving in a straight line",
}


# ------------------------------------------------------------------ Phase 5 events
def parse_events(data) -> List[dict]:
    """events.json is {"items": [...]}; also accepts {"events": [...]} or a bare list."""
    items = data if isinstance(data, list) else first_of(data, ["items", "events"], [])
    out = []
    for i, e in enumerate(items):
        etype = e.get("event_type") or "event"
        cls = first_of(e, ["object_class", "class_name"])
        start = first_of(e, ["start_time", "start_sec"])
        if start is None:
            raise IndexingValidationError(f"Event {i} has no start_time (keys: {sorted(e)}).")
        phrase = _EVENT_PHRASES.get(etype, "{c} " + etype.replace("_", " "))
        desc = e.get("description") or phrase.format(c=cls or "object")
        eid = e.get("event_id") or f"{etype}:{e.get('track_id')}:{e.get('start_frame', i)}:{e.get('end_frame', '')}"
        out.append({"event_id": eid, "event_type": etype, "description": desc,
                    "start_sec": float(start), "end_sec": float(first_of(e, ["end_time", "end_sec"], start)),
                    "start_frame": e.get("start_frame"), "end_frame": e.get("end_frame"),
                    "track_id": e.get("track_id"), "objects": [cls] if cls else [],
                    "confidence": e.get("score", e.get("confidence"))})
    return out


class EventIndexer:
    """
    Stores Phase-5 events (events.json) as searchable points: a short description is embedded
    (e.g. "car coming to a stop") and the structured fields go in the payload so you can filter by
    event_type / object / time. embed_fn: List[str] -> (N, D) array; use the SAME model at query time.
    """

    def __init__(self, config: Optional[VectorStoreConfig] = None, store: Optional[QdrantStore] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("EventIndexer", self.config.log_level)
        self.store = store or QdrantStore(self.config)

    def index_video(self, video_name: str, embed_fn: Callable[[List[str]], np.ndarray], model_name: str,
                    events_path: Optional[str] = None, reindex: bool = True) -> dict:
        if not model_name:
            raise ValueError("model_name is required (it selects the event collection).")
        path = Path(events_path) if events_path else self.config.events_path(video_name)
        if not path.exists():
            raise FileNotFoundError(f"Events file not found: {path}. Run Phase 5 first "
                                    f"(or set VectorStoreConfig.events_root / pass events_path).")
        with open(path, "r", encoding="utf-8") as f:
            events = parse_events(json.load(f))
        if not events:
            raise IndexingValidationError("No events to index.")

        vectors = l2_normalize(np.asarray(embed_fn([e["description"] for e in events]), dtype=np.float32))
        validate_embeddings(vectors, events, None)

        ids, payloads, seen = [], [], set()
        for e in events:
            pid = make_event_id(video_name, e["event_id"])
            if pid in seen:
                raise IndexingValidationError(f"Duplicate event id {e['event_id']!r} in '{video_name}'.")
            seen.add(pid)
            ids.append(pid)
            payloads.append({"modality": "event", "video_name": video_name, **e,
                             "timestamp": format_timestamp(e["start_sec"]), "model_name": model_name,
                             "attributes": {"track_id": e["track_id"], "start_frame": e["start_frame"],
                                            "end_frame": e["end_frame"]}})

        collection = self.config.event_collection_for(model_name)
        self.store.ensure_collection(collection, int(vectors.shape[1]), EVENT_PAYLOAD_INDEXES)
        stale = self.store.replace_video_points(collection, video_name, ids, vectors, payloads,
                                                batch_size=self.config.batch_size, reindex=reindex)
        return {"video_name": video_name, "collection_name": collection, "model_name": model_name,
                "num_indexed": len(ids), "num_stale_removed": stale}


# ------------------------------------------------------------------ Phase 4 tracks
def load_frame_objects(path) -> Dict[int, List[dict]]:
    """trajectories.json -> {frame_number: [{class_name, track_id, confidence, bbox}]}.
    Tolerant of layout: tracks as list/dict, points under points|trajectory|observations|..., or a flat
    list of per-frame rows. Raises with the keys it saw if nothing can be parsed."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tracks = data if isinstance(data, list) else first_of(data, ["tracks", "trajectories", "items"], data)
    if isinstance(tracks, dict):
        tracks = [{"track_id": k, **v} if isinstance(v, dict) else {"track_id": k, "points": v}
                  for k, v in tracks.items()]
    frames: Dict[int, List[dict]] = {}

    def add(frame, tid, cls, p):
        if frame is None:
            return
        frames.setdefault(int(frame), []).append({
            "class_name": cls, "track_id": tid, "confidence": first_of(p, ["confidence", "conf", "score"]),
            "bbox": first_of(p, ["bbox", "box", "xyxy"])})

    cls_keys = ["class_name", "object_class", "class", "label", "category"]
    for t in tracks if isinstance(tracks, list) else []:
        if not isinstance(t, dict):
            continue
        tid, tcls = t.get("track_id", t.get("id")), first_of(t, cls_keys)
        pts = first_of(t, ["points", "trajectory", "observations", "detections", "frames", "path"])
        if isinstance(pts, list):
            for p in pts:
                if isinstance(p, dict):
                    add(first_of(p, ["frame", "frame_index", "frame_idx", "frame_number"]), tid,
                        first_of(p, cls_keys, tcls), p)
        else:   # flat row: one detection per entry
            add(first_of(t, ["frame", "frame_index", "frame_idx", "frame_number"]), tid, tcls, t)
    if not frames:
        seen = sorted(data) if isinstance(data, dict) else (sorted(data[0]) if data and isinstance(data[0], dict) else [])
        raise IndexingValidationError(f"Could not read per-frame detections from {path}. Top-level keys seen: {seen}.")
    return frames


class DetectionIndexer:
    """
    Attaches Phase-4 object/track info to the EXISTING frame points, matching on the frame number
    stored when frames were indexed (assumed to be the same frame numbering as the tracker's).
    Run AFTER VideoIndexer.index_video().
    """

    def __init__(self, config: Optional[VectorStoreConfig] = None, store: Optional[QdrantStore] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("DetectionIndexer", self.config.log_level)
        self.store = store or QdrantStore(self.config)

    def attach(self, video_name: str, model_name: Optional[str] = None,
               detections_path: Optional[str] = None, max_frame_gap: int = 5) -> dict:
        """max_frame_gap: a track counts as present in an indexed frame if it was observed within
        this many frames of it (frames are sampled, tracker output may be denser or sparser)."""
        path = Path(detections_path) if detections_path else self.config.detections_path(video_name)
        if not path.exists():
            raise FileNotFoundError(f"Tracking file not found: {path}. Run the tracking phase first "
                                    f"(or pass detections_path).")
        if model_name is None:
            with open(self.config.embedding_metadata_path(video_name), "r", encoding="utf-8") as f:
                model_name = json.load(f).get("model_name")
        collection = self.config.collection_for(model_name)
        if not self.store.collection_exists(collection):
            raise IndexingValidationError(f"Collection '{collection}' missing. Index the frames first.")

        by_frame = load_frame_objects(path)
        keys = sorted(by_frame)
        updated = no_frame_number = 0
        for pid, payload in self.store.scroll_payloads(collection, video_name):
            fn = payload.get("frame_number")
            if fn is None:
                no_frame_number += 1
                continue
            lo, hi = bisect_left(keys, fn - max_frame_gap), bisect_left(keys, fn + max_frame_gap + 1)
            best: Dict[object, tuple] = {}      # per track: closest observation
            for k in keys[lo:hi]:
                for o in by_frame[k]:
                    tid = o["track_id"]
                    if tid not in best or abs(k - fn) < best[tid][0]:
                        best[tid] = (abs(k - fn), o)
            objs = [o for _, o in best.values()]
            self.store.set_payload(collection, pid, {
                "objects": sorted({o["class_name"] for o in objs if o.get("class_name")}),
                "object_count": len(objs),
                "track_ids": sorted({o["track_id"] for o in objs if o.get("track_id") is not None}, key=str),
                "detections": objs})
            updated += 1
        if no_frame_number:
            self.logger.warning("%d frame point(s) had no frame_number; skipped.", no_frame_number)
        return {"video_name": video_name, "collection_name": collection,
                "frames_updated": updated, "frames_without_frame_number": no_frame_number}