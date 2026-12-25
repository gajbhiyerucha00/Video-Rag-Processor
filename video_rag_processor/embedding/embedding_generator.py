"""
EmbeddingGenerator: frames + metadata.json (Video Processing Module)
  -> CLIP/SigLIP image embeddings -> embeddings.npy + embedding_metadata.json
"""
import json
import time
from typing import List, Optional, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import EmbeddingConfig
from .embedding_model import BaseEmbedder, get_embedder
from .utils import setup_logger, get_package_version, write_json_atomic, save_npy_atomic


class EmbeddingValidationError(Exception):
    pass


class EmbeddingGenerator:
    def __init__(self, config: Optional[EmbeddingConfig] = None, embedder: Optional[BaseEmbedder] = None):
        self.config = config or EmbeddingConfig()
        self.logger = setup_logger("EmbeddingGenerator", self.config.log_level)
        # An embedder can be injected (used by tests) to avoid loading real weights.
        self.embedder = embedder or get_embedder(
            self.config.model_type, self.config.resolved_model_name(), self.config.device)
        self.logger.info("Using %s embedder '%s' (dim=%d)",
                         self.embedder.model_type, self.embedder.model_name, self.embedder.embedding_dim)

    def generate_for_video(self, video_name: str) -> dict:
        start = time.time()
        meta_path = self.config.video_metadata_path(video_name)
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found. Run the Video Processing Module first.")
        with open(meta_path, "r", encoding="utf-8") as f:
            entries = json.load(f).get("frames", [])
        if not entries:
            self.logger.warning("No frames listed in %s.", meta_path)

        frames_dir = self.config.frames_dir(video_name)
        vectors: List[np.ndarray] = []
        records: List[dict] = []
        skipped = 0
        skipped_frames: List[dict] = []
        batch_imgs: List[Image.Image] = []
        batch_recs: List[dict] = []

        def flush():
            nonlocal batch_imgs, batch_recs
            if not batch_imgs:
                return
            out = np.asarray(self.embedder.embed_images(batch_imgs))
            if out.ndim != 2 or out.shape[0] != len(batch_imgs):
                raise EmbeddingValidationError(
                    f"Embedder returned shape {out.shape} for {len(batch_imgs)} images; "
                    f"expected ({len(batch_imgs)}, {self.embedder.embedding_dim})."
                )
            if out.shape[1] != self.embedder.embedding_dim:
                raise EmbeddingValidationError(
                    f"Embedder returned dim {out.shape[1]}, expected {self.embedder.embedding_dim}."
                )
            for vec, rec in zip(out, batch_recs):
                rec["embedding_index"] = len(records)   # position in embeddings.npy
                records.append(rec)
                vectors.append(vec)
            batch_imgs, batch_recs = [], []

        for e in entries:
            fn = e.get("frame_filename")
            path = frames_dir / fn if fn else None
            if path is None or not path.exists():
                self.logger.warning("Frame missing, skipping: %s", path or e)
                skipped += 1
                skipped_frames.append({"frame_filename": fn, "reason": "file missing"})
                continue
            try:
                with Image.open(path) as im:
                    img = im.convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                self.logger.warning("Unreadable frame skipped: %s (%s)", path, exc)
                skipped += 1
                skipped_frames.append({"frame_filename": fn, "reason": f"unreadable image: {exc}"})
                continue
            batch_imgs.append(img)
            # Timestamps are copied verbatim from metadata.json, never recomputed.
            batch_recs.append({
                "frame_filename": fn,
                "frame_path": str(path),
                "frame_index": e.get("frame_index"),
                "timestamp_sec": e.get("timestamp_sec"),
                "timestamp": e.get("timestamp"),
                "timestamp_precise": e.get("timestamp_precise"),
            })
            if len(batch_imgs) >= self.config.batch_size:
                flush()
                self.logger.info("Embedded %d/%d frames...", len(records), len(entries))
        flush()

        arr = (np.stack(vectors).astype(np.float32) if vectors
               else np.empty((0, self.embedder.embedding_dim), dtype=np.float32))
        self._validate(arr, records)

        self.config.embeddings_dir(video_name).mkdir(parents=True, exist_ok=True)
        save_npy_atomic(self.config.embeddings_path(video_name), arr)

        elapsed = time.time() - start
        result = {
            "video_name": video_name,
            "model_type": self.embedder.model_type,
            "model_name": self.embedder.model_name,
            "embedding_dim": self.embedder.embedding_dim,
            "num_frames_total": len(entries),
            "num_embeddings": len(records),
            "num_skipped": skipped,
            "skipped_frames": skipped_frames,
            "library_versions": {
                pkg: get_package_version(pkg) for pkg in ("torch", "transformers", "numpy", "Pillow")
            },
            "processing_time_sec": round(elapsed, 3),
            "embeddings_file": str(self.config.embeddings_path(video_name)),
            "frames": records,
        }
        write_json_atomic(self.config.embedding_metadata_path(video_name), result)
        self.logger.info("Done. %d embeddings (dim=%d) in %.2fs (%d skipped).",
                         len(records), self.embedder.embedding_dim, elapsed, skipped)
        return result

    def generate_text_embedding(self, text: Union[str, List[str]]) -> np.ndarray:
        """Normalized text embedding in the same space as the frame embeddings."""
        if isinstance(text, str):
            if not text.strip():
                raise ValueError("Query text must be a non-empty string.")
        elif isinstance(text, list):
            if not text or not all(isinstance(t, str) and t.strip() for t in text):
                raise ValueError("Query list must contain only non-empty strings.")
        else:
            raise ValueError(f"Query must be a string or list of strings, got {type(text).__name__}.")
        return self.embedder.embed_text(text)

    def _validate(self, arr: np.ndarray, records: List[dict]) -> None:
        if arr.shape[0] != len(records):
            raise EmbeddingValidationError(f"Embedding count {arr.shape[0]} != metadata records {len(records)}")
        if arr.size == 0:
            return
        if not np.isfinite(arr).all():
            raise EmbeddingValidationError("Embeddings contain NaN/Inf.")
        if arr.shape[1] != self.embedder.embedding_dim:
            raise EmbeddingValidationError(f"Dim mismatch: {arr.shape[1]} vs {self.embedder.embedding_dim}")
        if not np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-3):
            raise EmbeddingValidationError("Some embeddings are not unit-normalized.")
