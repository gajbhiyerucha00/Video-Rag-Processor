"""VideoIndexer.index_video(): embeddings.npy + embedding_metadata.json -> Qdrant (visual frames)."""
import json
from pathlib import Path
from typing import Optional

import numpy as np

from .config import VectorStoreConfig, VISUAL_PAYLOAD_INDEXES
from .qdrant_store import QdrantStore
from .utils import setup_logger, make_point_id, l2_normalize, is_normalized


class IndexingValidationError(Exception):
    pass


def validate_embeddings(vectors: np.ndarray, records: list, declared_dim: Optional[int]) -> None:
    """Shared by the visual, transcript and event indexers."""
    if vectors.ndim != 2:
        raise IndexingValidationError(f"Embeddings must be 2D, got shape {vectors.shape}.")
    if vectors.shape[0] == 0:
        raise IndexingValidationError("No vectors to index (embeddings are empty).")
    if vectors.shape[0] != len(records):
        raise IndexingValidationError(f"Vector count ({vectors.shape[0]}) != metadata records ({len(records)}).")
    if declared_dim is not None and vectors.shape[1] != declared_dim:
        raise IndexingValidationError(
            f"Vector dim {vectors.shape[1]} != embedding_dim {declared_dim} declared in metadata.")
    if not np.isfinite(vectors).all():
        raise IndexingValidationError("Embeddings contain NaN/Inf; refusing to index.")


class VideoIndexer:
    def __init__(self, config: Optional[VectorStoreConfig] = None, store: Optional[QdrantStore] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("VideoIndexer", self.config.log_level)
        self.store = store or QdrantStore(self.config)

    def index_video(self, video_name: str, embeddings_path: Optional[str] = None,
                    metadata_path: Optional[str] = None, reindex: bool = True) -> dict:
        """
        Index one video's frame embeddings into the collection for its embedding model.

        NOTE: re-indexing overwrites each frame's payload, which removes object/detection
        info attached earlier. Re-run DetectionIndexer.attach() afterwards (UnifiedIndexer
        does this in the right order).
        """
        emb_path = Path(embeddings_path) if embeddings_path else self.config.embeddings_path(video_name)
        meta_path = Path(metadata_path) if metadata_path else self.config.embedding_metadata_path(video_name)
        if not emb_path.exists():
            raise FileNotFoundError(f"Embeddings file not found: {emb_path}. Run the Embedding Module first.")
        if not meta_path.exists():
            raise FileNotFoundError(f"Embedding metadata not found: {meta_path}. Run the Embedding Module first.")

        vectors = np.load(emb_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        records = meta.get("frames", [])
        model_name = meta.get("model_name")
        if not model_name:
            raise IndexingValidationError(
                "embedding_metadata.json has no 'model_name'; cannot choose a model-specific collection.")

        validate_embeddings(vectors, records, meta.get("embedding_dim"))
        if not is_normalized(vectors):
            self.logger.warning("Vectors not unit-normalized; normalizing before indexing.")
            vectors = l2_normalize(vectors)

        collection = self.config.collection_for(model_name)
        dim = int(vectors.shape[1])
        self.store.ensure_collection(collection, dim, VISUAL_PAYLOAD_INDEXES)

        ids, payloads = self._build_points(video_name, records, model_name)
        stale = self.store.replace_video_points(collection, video_name, ids, vectors, payloads,
                                                batch_size=self.config.batch_size, reindex=reindex)
        self.logger.info("Indexing complete for '%s': %d points in '%s'.", video_name, len(ids), collection)
        return {"video_name": video_name, "collection_name": collection,
                "embedding_dim": dim, "model_name": model_name,
                "num_vectors_loaded": int(vectors.shape[0]),
                "num_metadata_records": len(records), "num_indexed": len(ids),
                "num_stale_removed": stale}

    def _build_points(self, video_name: str, records: list, model_name: str):
        ids, payloads, seen = [], [], set()
        for i, r in enumerate(records):
            fn = r.get("frame_filename") or f"frame_{i}"
            pid = make_point_id(video_name, fn)
            if pid in seen:
                raise IndexingValidationError(f"Duplicate point id for frame '{fn}' in '{video_name}'.")
            seen.add(pid)
            ids.append(pid)
            payloads.append({
                "modality": "visual",
                "video_name": video_name,
                "frame_filename": r.get("frame_filename"),
                "frame_number": r.get("frame_index"),
                "timestamp_seconds": r.get("timestamp_sec"),
                "timestamp": r.get("timestamp"),
                "model_name": model_name,
                "objects": [],          # filled by DetectionIndexer
            })
        return ids, payloads