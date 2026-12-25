"""
Test helpers. HashEmbedder and ScriptedLLM are TEST DOUBLES for the CLIP/text encoder and the generative
model (neither can be downloaded/called in a unit test). Everything else is the real project code: Qdrant
(in-memory), the Phase 2 indexer/searcher, retrieval, aggregation and generation logic.
"""
import json
import zlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from video_processor.utils import seconds_to_timestamp
from vector_store import QdrantStore, VectorStoreConfig, VideoIndexer, VideoSearcher
from video_rag import (JsonMapping, JsonTimelineRetriever, LLMClient, LLMResponse, Modality, RAGConfig,
                       VideoRAGPipeline, VisualRetriever)
from video_rag.retrievers import tokenize

DIM = 1024


def hash_embed(text: str) -> np.ndarray:
    """Bag-of-words hashing: texts sharing words get a high cosine (stand-in for an aligned CLIP space)."""
    v = np.zeros(DIM, dtype=np.float32)
    for token in tokenize(text):
        v[zlib.crc32(token.encode()) % DIM] += 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm else v


class ScriptedLLM(LLMClient):
    """Returns a fixed reply (str), computes one (callable), or raises it (Exception); records requests."""
    provider, model = "scripted", "scripted-1"

    def __init__(self, reply):
        self.reply, self.requests = reply, []

    def generate(self, request):
        self.requests.append(request)
        reply = self.reply(request) if callable(self.reply) else self.reply
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, "scripted-1", {"input_tokens": 1, "output_tokens": 1})


FRAMES = [  # (timestamp_sec, what the frame "shows")
    (10, "database normalization slide with tables"), (12, "database normalization slide with tables"),
    (14, "normalization forms diagram"), (60, "join query result table"), (62, "join query example"),
    (100, "speaker waving goodbye"),
]
TRANSCRIPT = [
    {"start": 9.0, "end": 13.0, "text": "Today we discuss database normalization"},
    {"start": 58.0, "end": 63.0, "text": "A join combines rows from two tables"},
    {"start": 100.0, "end": 104.0, "text": "Thanks for watching"},
]
OCR = [{"timestamp_sec": 11.0, "text": "Normalization: 1NF 2NF 3NF"}, {"timestamp_sec": 61.0, "text": "SELECT * FROM a JOIN b"}]


def build_project(root: Path, video: str = "lecture01", duration: float = 120.0) -> SimpleNamespace:
    """A small Phase 1/2-style project: metadata, frames, indexed frame embeddings, transcript and OCR files."""
    vdir = root / video
    for sub in ("frames", "embeddings", "transcript", "ocr"):
        (vdir / sub).mkdir(parents=True, exist_ok=True)
    (vdir / "metadata.json").write_text(json.dumps({"video_metadata": {"duration_sec": duration, "fps": 30.0}}))
    records = []
    for t, _ in FRAMES:
        name = f"frame_{t:07d}.jpg"
        cv2.imwrite(str(vdir / "frames" / name), np.full((90, 160, 3), t, dtype=np.uint8))
        records.append({"frame_filename": name, "frame_index": t * 30, "timestamp_sec": float(t),
                        "timestamp": seconds_to_timestamp(t)})
    np.save(vdir / "embeddings" / "embeddings.npy", np.stack([hash_embed(c) for _, c in FRAMES]))
    (vdir / "embeddings" / "embedding_metadata.json").write_text(json.dumps(
        {"model_name": "test/hash", "embedding_dim": DIM, "frames": records}))
    (vdir / "transcript" / "transcript.json").write_text(json.dumps({"segments": TRANSCRIPT}))
    (vdir / "ocr" / "ocr.json").write_text(json.dumps({"items": OCR}))

    vs_cfg = VectorStoreConfig(qdrant_mode="memory", processed_videos_root=str(root), collection_name="vf")
    store = QdrantStore(vs_cfg)
    VideoIndexer(vs_cfg, store=store).index_video(video)
    return SimpleNamespace(root=root, video=video, store=store,
                           searcher=VideoSearcher("test/hash", vs_cfg, store=store))


def make_pipeline(project, llm=None, **config_overrides) -> VideoRAGPipeline:
    root = project.root.as_posix()
    cfg = RAGConfig(processed_videos_root=root, **config_overrides)
    retrievers = [
        VisualRetriever(project.searcher, hash_embed),
        JsonTimelineRetriever(Modality.TRANSCRIPT, f"{root}/{{video_id}}/transcript/transcript.json"),
        JsonTimelineRetriever(Modality.OCR, f"{root}/{{video_id}}/ocr/ocr.json",
                              JsonMapping(items_key="items", end_key=None, time_key="timestamp_sec")),
    ]
    return VideoRAGPipeline(cfg, retrievers, llm=llm)