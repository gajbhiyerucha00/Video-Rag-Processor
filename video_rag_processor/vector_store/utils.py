"""Logging, deterministic point IDs, vector checks."""
import logging
import re
import sys
import uuid

import numpy as np


def setup_logger(name: str = "vector_store", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


def make_id(*parts) -> str:
    """Deterministic UUID from any parts. Re-indexing the same thing updates it in place."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "::".join(str(p) for p in parts)))


def make_point_id(video_name: str, frame_filename: str) -> str:
    """Frame point id. Identical to the old format, so already-indexed frames stay valid."""
    return make_id(video_name, frame_filename)


def make_segment_id(video_name: str, segment_index) -> str:
    return make_id(video_name, "segment", segment_index)


def make_event_id(video_name: str, event_id) -> str:
    return make_id(video_name, "event", event_id)


def format_timestamp(seconds) -> str:
    if seconds is None:
        return ""
    s = int(max(0, float(seconds)))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, eps, None)


def is_normalized(vectors: np.ndarray, atol: float = 1e-3) -> bool:
    return vectors.size == 0 or bool(np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=atol))


def slugify(text: str) -> str:
    """Make a model name safe for use inside a Qdrant collection name."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", text or "").strip("_")
    return slug or "unknown"


def first_of(d: dict, keys, default=None):
    """First non-None value among several possible key names (tolerates schema variations)."""
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return default