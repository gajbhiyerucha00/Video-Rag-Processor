"""Configuration for the Qdrant Unified Storage & Retrieval Module."""
from dataclasses import dataclass
from pathlib import Path

from .utils import slugify

# Payload fields that get an index on a Qdrant *server* (ignored in local/memory mode).
VISUAL_PAYLOAD_INDEXES = {"video_name": "keyword", "objects": "keyword", "timestamp_seconds": "float"}
TRANSCRIPT_PAYLOAD_INDEXES = {"video_name": "keyword", "start_sec": "float", "end_sec": "float"}
EVENT_PAYLOAD_INDEXES = {"video_name": "keyword", "event_type": "keyword", "objects": "keyword",
                         "start_sec": "float", "end_sec": "float"}


@dataclass
class VectorStoreConfig:
    # "local" = embedded on-disk (persistent), "server" = host:port, "memory" = tests
    qdrant_mode: str = "local"
    local_path: str = "qdrant_storage"
    host: str = "localhost"
    port: int = 6333
    prefer_grpc: bool = False

    # One collection per (modality, exact model checkpoint): "<prefix>__<model_slug>".
    # Vectors from different models/modalities never mix. payload["video_name"] scopes a search.
    collection_name: str = "video_frames"            # visual frames (kept for backward compatibility)
    transcript_collection_name: str = "video_transcripts"
    event_collection_name: str = "video_events"
    distance_metric: str = "Cosine"

    batch_size: int = 128
    processed_videos_root: str = "processed_videos"

    # Visual embeddings (existing)
    embeddings_subdir: str = "embeddings"
    embeddings_filename: str = "embeddings.npy"
    embedding_metadata_filename: str = "embedding_metadata.json"

    # Audio branch output: <audio_root>/<video_name>/ (the folder audio_pipeline writes).
    # Filenames are tried in order; if none match and the folder holds exactly one .npy / matching
    # .json, that one is used. Otherwise the indexer lists the folder so you can set the name here.
    audio_root: str = "audio_processed"
    transcript_embeddings_filenames: tuple = ("transcript_embeddings.npy", "segment_embeddings.npy",
                                              "embeddings.npy")
    transcript_metadata_filenames: tuple = ("transcript_embedding_metadata.json", "embedding_metadata.json",
                                            "transcript_metadata.json", "segments.json")

    # Phase 4 tracking: <processed_videos_root>/<video>/tracking/trajectories.json
    tracking_subdir: str = "tracking"
    detections_filename: str = "trajectories.json"

    # Phase 5 events: <events_root>/<video>/events.json  (same layout as --output-root <events_root>)
    events_root: str = "processed_videos"
    events_filename: str = "events.json"

    log_level: str = "INFO"

    # ---- collection names ----
    def collection_for(self, model_name: str) -> str:
        """Visual-frame collection for this exact model checkpoint."""
        return f"{self.collection_name}__{slugify(model_name)}"

    def transcript_collection_for(self, model_name: str) -> str:
        return f"{self.transcript_collection_name}__{slugify(model_name)}"

    def event_collection_for(self, model_name: str) -> str:
        return f"{self.event_collection_name}__{slugify(model_name)}"

    # ---- file locations ----
    def _video_dir(self, video_name: str) -> Path:
        return Path(self.processed_videos_root) / video_name

    def embeddings_path(self, video_name: str) -> Path:
        return self._video_dir(video_name) / self.embeddings_subdir / self.embeddings_filename

    def embedding_metadata_path(self, video_name: str) -> Path:
        return self._video_dir(video_name) / self.embeddings_subdir / self.embedding_metadata_filename

    def audio_dir(self, video_name: str) -> Path:
        return Path(self.audio_root) / video_name

    def detections_path(self, video_name: str) -> Path:
        return self._video_dir(video_name) / self.tracking_subdir / self.detections_filename

    def events_path(self, video_name: str) -> Path:
        return Path(self.events_root) / video_name / self.events_filename