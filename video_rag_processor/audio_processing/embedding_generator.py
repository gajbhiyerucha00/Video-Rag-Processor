"""AudioEmbeddingGenerator: transcript_segments.json -> transcript_embeddings.npy + metadata.

Row i of the .npy file corresponds to metadata["segments"][i] (`embedding_index == i`).
"""
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .config import AudioProcessingConfig
from .exceptions import EmbeddingError
from .text_embedder import TranscriptTextEmbedder
from .utils import get_package_version, make_transcript_point_id, read_json, save_npy_atomic, setup_logger, write_json_atomic


class AudioEmbeddingGenerator:
    def __init__(self, config: Optional[AudioProcessingConfig] = None,
                 embedder: Optional[TranscriptTextEmbedder] = None):
        self.config = config or AudioProcessingConfig()
        self.logger = setup_logger("AudioEmbeddingGenerator", self.config.log_level)
        self.embedder = embedder or TranscriptTextEmbedder(self.config)

    def generate_for_video(self, video_name: str, segments_path: Optional[str] = None) -> Dict[str, Any]:
        path = Path(segments_path) if segments_path else self.config.segments_path(video_name)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run transcript segmentation first.")
        return self.generate(video_name, read_json(path).get("segments", []))

    def generate(self, video_name: str, segments: List[dict]) -> Dict[str, Any]:
        start = time.time()
        c = self.config
        dim = self.embedder.embedding_dim

        valid: List[dict] = []
        skipped: List[dict] = []
        for s in segments:
            if not isinstance(s.get("text"), str) or not s["text"].strip():
                skipped.append({"segment_id": s.get("segment_id"), "reason": "empty text"})
            else:
                valid.append(s)

        vectors: List[np.ndarray] = []
        records: List[dict] = []
        failed: List[dict] = []
        bs = c.text_embedding_batch_size
        for b in range(0, len(valid), bs):
            batch = valid[b:b + bs]
            try:
                out = self.embedder.embed_texts([s["text"] for s in batch])
                pairs = list(zip(batch, out))
            except EmbeddingError as exc:
                # Isolate the bad segment(s) instead of failing the whole video.
                self.logger.warning("Batch %d failed (%s); retrying segments one by one.", b // bs, exc)
                pairs = []
                for s in batch:
                    try:
                        pairs.append((s, self.embedder.embed_texts([s["text"]])[0]))
                    except EmbeddingError as exc2:
                        failed.append({"segment_id": s.get("segment_id"), "reason": str(exc2)})
            for s, vec in pairs:
                records.append({
                    "embedding_index": len(records), "video_name": video_name,
                    "segment_id": s.get("segment_id"),
                    "start_time_sec": s.get("start_time_sec"), "end_time_sec": s.get("end_time_sec"),
                    "start_timestamp": s.get("start_timestamp"), "end_timestamp": s.get("end_timestamp"),
                    "transcript_text": s["text"], "source_segment_ids": s.get("source_segment_ids"),
                    "timestamp_precision": s.get("timestamp_precision"),
                    "embedding_model": self.embedder.model_name,
                })
                vectors.append(vec)

        if valid and not records:
            raise EmbeddingError(f"All {len(valid)} segment(s) failed to embed; first error: "
                                 f"{failed[0]['reason'] if failed else 'unknown'}")
        arr = np.stack(vectors).astype(np.float32) if vectors else np.empty((0, dim), dtype=np.float32)
        self._validate(arr, records, dim)

        save_npy_atomic(c.embeddings_path(video_name), arr)
        meta = {
            "video_name": video_name,
            "embedding_model": self.embedder.model_name, "model_type": self.embedder.model_type,
            "embedding_dim": dim, "normalized": bool(self.embedder.normalize),
            "document_prefix": c.document_prefix, "query_prefix": c.query_prefix,
            "num_segments_total": len(segments), "num_embeddings": len(records),
            "num_skipped": len(skipped), "skipped_segments": skipped,
            "num_failed": len(failed), "failed_segments": failed,
            "qdrant_collection": c.transcript_collection_name,
            "library_versions": {p: get_package_version(p) for p in ("sentence-transformers", "torch", "numpy")},
            "processing_time_sec": round(time.time() - start, 3),
            "embeddings_file": str(c.embeddings_path(video_name)),
            "segments": records,
        }
        write_json_atomic(c.embedding_metadata_path(video_name), meta)
        self.logger.info("Embedded %d/%d segments (dim=%d, skipped=%d, failed=%d).",
                         len(records), len(segments), dim, len(skipped), len(failed))
        return meta

    def _validate(self, arr: np.ndarray, records: List[dict], dim: int) -> None:
        if arr.shape[0] != len(records):
            raise EmbeddingError(f"Embedding count {arr.shape[0]} != metadata records {len(records)}.")
        if arr.size == 0:
            return
        if arr.shape[1] != dim:
            raise EmbeddingError(f"Embedding dim {arr.shape[1]} != expected {dim}.")
        if not np.isfinite(arr).all():
            raise EmbeddingError("Embeddings contain NaN/Inf.")
        if self.embedder.normalize and not np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-3):
            raise EmbeddingError("Embeddings are not unit-normalized although normalization is enabled.")


# ----------------------------------------------------------------------------------------
# Qdrant preparation (no Qdrant calls here; the vector-store phase does the upsert)
# ----------------------------------------------------------------------------------------
def build_qdrant_points(embeddings_path, metadata_path) -> List[dict]:
    """Return [{'id', 'vector', 'payload'}] ready for a `transcript_embeddings` Qdrant collection.

    Payload fields: video_name, segment_id, start_time_sec, end_time_sec, transcript_text, embedding_model.
    Use a collection separate from the CLIP/SigLIP frame collections (different vector space)."""
    vectors = np.load(embeddings_path)
    meta = read_json(metadata_path)
    recs = meta.get("segments", [])
    if vectors.shape[0] != len(recs):
        raise EmbeddingError(f"{vectors.shape[0]} vectors vs {len(recs)} metadata records.")
    return [{
        "id": make_transcript_point_id(r["video_name"], r["segment_id"]),
        "vector": vectors[i],
        "payload": {k: r[k] for k in ("video_name", "segment_id", "start_time_sec", "end_time_sec",
                                      "transcript_text", "embedding_model")},
    } for i, r in enumerate(recs)]
