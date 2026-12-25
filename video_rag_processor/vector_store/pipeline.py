"""UnifiedIndexer: index every branch of one video in the correct order."""
from typing import Callable, List, Optional

import numpy as np

from .config import VectorStoreConfig
from .indexer import VideoIndexer
from .metadata_indexer import DetectionIndexer, EventIndexer
from .qdrant_store import QdrantStore
from .transcript_indexer import TranscriptIndexer
from .utils import setup_logger


class UnifiedIndexer:
    def __init__(self, config: Optional[VectorStoreConfig] = None, store: Optional[QdrantStore] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("UnifiedIndexer", self.config.log_level)
        self.store = store or QdrantStore(self.config)
        self.visual = VideoIndexer(self.config, self.store)
        self.transcript = TranscriptIndexer(self.config, self.store)
        self.detections = DetectionIndexer(self.config, self.store)
        self.events = EventIndexer(self.config, self.store)

    def index_video(self, video_name: str,
                    event_embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
                    event_model_name: Optional[str] = None, reindex: bool = True) -> dict:
        """Order matters: frames first (they reset payloads), then detections on top of them.
        A branch whose input files are missing is skipped, not fatal."""
        summary = {}
        visual_model = None

        def run(name, fn):
            try:
                summary[name] = fn()
            except FileNotFoundError as exc:
                summary[name] = {"skipped": str(exc)}
                self.logger.warning("%s skipped: %s", name, exc)

        def do_visual():
            nonlocal visual_model
            res = self.visual.index_video(video_name, reindex=reindex)
            visual_model = res["model_name"]
            return res

        run("visual", do_visual)
        run("transcript", lambda: self.transcript.index_video(video_name, reindex=reindex))
        if visual_model:
            run("detections", lambda: self.detections.attach(video_name, model_name=visual_model))
        else:
            summary["detections"] = {"skipped": "visual frames not indexed"}
        if event_embed_fn and event_model_name:
            run("events", lambda: self.events.index_video(video_name, event_embed_fn, event_model_name,
                                                          reindex=reindex))
        else:
            summary["events"] = {"skipped": "no event_embed_fn / event_model_name given"}
        return summary