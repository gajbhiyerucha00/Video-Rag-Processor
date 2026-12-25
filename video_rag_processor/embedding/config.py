"""Configuration for the CLIP/SigLIP Embedding Module."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_MODEL_NAMES = {
    "clip": "openai/clip-vit-base-patch32",
    "siglip": "google/siglip-base-patch16-224",
}


@dataclass
class EmbeddingConfig:
    model_type: str = "clip"            # "clip" or "siglip"
    model_name: Optional[str] = None    # None -> default for model_type
    device: str = "auto"                # "auto" | "cuda" | "cpu"
    batch_size: int = 16

    processed_videos_root: str = "processed_videos"
    frame_subdir: str = "frames"
    video_metadata_filename: str = "metadata.json"
    embeddings_subdir: str = "embeddings"
    embeddings_filename: str = "embeddings.npy"
    embedding_metadata_filename: str = "embedding_metadata.json"
    log_level: str = "INFO"

    def resolved_model_name(self) -> str:
        if self.model_name:
            return self.model_name
        try:
            return DEFAULT_MODEL_NAMES[self.model_type]
        except KeyError as exc:
            raise ValueError(f"Unknown model_type {self.model_type!r}; expected {list(DEFAULT_MODEL_NAMES)}") from exc

    def video_dir(self, v: str) -> Path: return Path(self.processed_videos_root) / v
    def frames_dir(self, v: str) -> Path: return self.video_dir(v) / self.frame_subdir
    def video_metadata_path(self, v: str) -> Path: return self.video_dir(v) / self.video_metadata_filename
    def embeddings_dir(self, v: str) -> Path: return self.video_dir(v) / self.embeddings_subdir
    def embeddings_path(self, v: str) -> Path: return self.embeddings_dir(v) / self.embeddings_filename
    def embedding_metadata_path(self, v: str) -> Path: return self.embeddings_dir(v) / self.embedding_metadata_filename
