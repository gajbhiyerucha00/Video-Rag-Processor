"""TranscriptIndexer: transcript segment embeddings + metadata -> Qdrant (audio branch)."""
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .config import VectorStoreConfig, TRANSCRIPT_PAYLOAD_INDEXES
from .indexer import IndexingValidationError, validate_embeddings
from .qdrant_store import QdrantStore
from .utils import (setup_logger, make_segment_id, l2_normalize, is_normalized,
                    format_timestamp, first_of)


class TranscriptIndexer:
    """
    Reads <audio_root>/<video_name>/ : one .npy of segment embeddings (row i = segment with
    embedding_index i) and one JSON with the segments. Segment keys understood include
    start_time_sec / end_time_sec / transcript_text / segment_id / embedding_index, plus the
    variants below. Tolerated JSON shapes:
      {"model_name"|"embedding_model": "...", "embedding_dim": 384,
       "segments"|"transcript_segments": [{"start"|"start_sec"|"start_time": 0.0, "end"...: 4.2, "text": "..."}]}
    or a bare list of segments (then pass model_name=...).
    """

    def __init__(self, config: Optional[VectorStoreConfig] = None, store: Optional[QdrantStore] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("TranscriptIndexer", self.config.log_level)
        self.store = store or QdrantStore(self.config)

    def _find_files(self, video_name: str) -> Tuple[Path, Path]:
        d = self.config.audio_dir(video_name)
        if not d.is_dir():
            raise FileNotFoundError(f"Audio output folder not found: {d}. Run audio_pipeline for this video first.")
        listing = sorted(p.name for p in d.rglob("*") if p.is_file())

        def pick(names, pattern):
            for n in names:
                hits = list(d.rglob(n))
                if hits:
                    return hits[0]
            hits = list(d.rglob(pattern))
            if len(hits) == 1:
                return hits[0]
            raise FileNotFoundError(
                f"Could not tell which '{pattern}' file to use in {d}. Files there: {listing}. "
                f"Set the filename in VectorStoreConfig or pass explicit paths.")

        return (pick(self.config.transcript_embeddings_filenames, "*.npy"),
                pick(self.config.transcript_metadata_filenames, "*.json"))

    def index_video(self, video_name: str, embeddings_path: Optional[str] = None,
                    metadata_path: Optional[str] = None, model_name: Optional[str] = None,
                    reindex: bool = True) -> dict:
        if embeddings_path and metadata_path:
            emb_path, meta_path = Path(embeddings_path), Path(metadata_path)
        else:
            emb_path, meta_path = self._find_files(video_name)
        for p in (emb_path, meta_path):
            if not p.exists():
                raise FileNotFoundError(f"Transcript file not found: {p}.")

        vectors = np.load(emb_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, list):
            segments, declared_dim = meta, None
        else:
            segments = first_of(meta, ["segments", "transcript_segments", "items"], [])
            declared_dim = meta.get("embedding_dim")
            model_name = model_name or first_of(meta, ["model_name", "embedding_model"])
        if not model_name and segments:
            model_name = first_of(segments[0], ["embedding_model", "model_name"])
        if not model_name:
            raise IndexingValidationError("No model name in the transcript metadata; pass model_name=...")
        if segments and all(isinstance(x, dict) and x.get("embedding_index") is not None for x in segments):
            segments = sorted(segments, key=lambda x: x["embedding_index"])   # row i of the .npy = embedding_index i

        validate_embeddings(vectors, segments, declared_dim)
        if not is_normalized(vectors):
            vectors = l2_normalize(vectors)

        collection = self.config.transcript_collection_for(model_name)
        self.store.ensure_collection(collection, int(vectors.shape[1]), TRANSCRIPT_PAYLOAD_INDEXES)
        ids, payloads = self._build_points(video_name, segments, model_name)
        stale = self.store.replace_video_points(collection, video_name, ids, vectors, payloads,
                                                batch_size=self.config.batch_size, reindex=reindex)
        return {"video_name": video_name, "collection_name": collection, "model_name": model_name,
                "num_indexed": len(ids), "num_stale_removed": stale,
                # embed queries exactly like the audio module did (some models need e.g. "query: ")
                "query_prefix": (meta.get("query_prefix") or "") if isinstance(meta, dict) else ""}

    def _build_points(self, video_name: str, segments: list, model_name: str):
        ids, payloads, seen = [], [], set()
        for i, s in enumerate(segments):
            idx = first_of(s, ["segment_id", "segment_index", "index", "id", "embedding_index"], i)
            pid = make_segment_id(video_name, idx)
            if pid in seen:
                raise IndexingValidationError(f"Duplicate segment index {idx} in '{video_name}'.")
            seen.add(pid)
            start = first_of(s, ["start_time_sec", "start", "start_sec", "start_time", "start_seconds"])
            end = first_of(s, ["end_time_sec", "end", "end_sec", "end_time", "end_seconds"], start)
            if start is None:
                raise IndexingValidationError(f"Segment {idx} has no start time (keys: {sorted(s)}).")
            ids.append(pid)
            payloads.append({"modality": "transcript", "video_name": video_name, "segment_index": idx,
                             "start_sec": float(start), "end_sec": float(end),
                             "timestamp": format_timestamp(start),
                             "text": first_of(s, ["transcript_text", "text"], ""),
                             "source_segment_ids": s.get("source_segment_ids"),
                             "model_name": model_name})
        return ids, payloads