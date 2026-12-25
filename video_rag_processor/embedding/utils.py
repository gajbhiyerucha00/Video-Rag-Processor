"""Logging, device resolution, vector normalization."""
import json
import logging
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

import numpy as np


def setup_logger(name: str = "embedding", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


def resolve_device(device: str):
    """Torch is imported lazily so this module works without it (e.g. in tests)."""
    import torch
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, eps, None)


def extract_feature_tensor(output):
    """
    Return the embedding tensor from get_image_features/get_text_features.

    transformers 4.x returns a plain tensor; 5.x returns an output object whose
    `.pooler_output` holds the (projected) embedding.
    """
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "detach"):
        return output
    raise TypeError(f"Unexpected feature output type: {type(output).__name__}")


def get_package_version(package_name: str) -> Optional[str]:
    """Installed package version, or None if not installed."""
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def write_json_atomic(path, data) -> None:
    """Write JSON via a temp file + rename so a crash can't leave a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def save_npy_atomic(path, array: np.ndarray) -> None:
    """np.save via a temp file + rename (temp name ends in .npy so numpy keeps it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)
