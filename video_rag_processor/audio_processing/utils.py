"""Shared helpers: logging, timestamps, filenames, atomic writes, WAV streaming.

Conventions (logger format, atomic writes, filename sanitising) intentionally
mirror video_processor/utils.py and embedding/utils.py so outputs line up:
`audio_processed/<video_name>/` uses the SAME <video_name> as
`processed_videos/<video_name>/`.
"""
import json
import logging
import os
import re
import sys
import uuid
import wave
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------- logging
def setup_logger(name: str = "audio_processing", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


# ------------------------------------------------------------- timestamps
def seconds_to_timestamp_ms(seconds: float) -> str:
    """Seconds -> HH:MM:SS.mmm (same format as video_processor's `timestamp_precise`)."""
    total_ms = int(round(max(0.0, float(seconds)) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def seconds_to_timestamp(seconds: float) -> str:
    """Seconds -> HH:MM:SS (same format as video_processor's `timestamp`)."""
    return seconds_to_timestamp_ms(seconds)[:8]


# --------------------------------------------------------------- filenames
def sanitize_filename(name: str) -> str:
    """Identical rule to video_processor.utils.sanitize_filename (keeps folder names in sync)."""
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return stem or "video"


# ------------------------------------------------------------ atomic writes
def write_json_atomic(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_npy_atomic(path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def read_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------- misc
def get_package_version(package_name: str) -> Optional[str]:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def resolve_device(device: str = "auto") -> str:
    """'auto' -> 'cuda' if available else 'cpu'. Torch is imported lazily."""
    if device and device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, eps, None)


def make_transcript_point_id(video_name: str, segment_id: int) -> str:
    """Deterministic Qdrant point id for a transcript segment (separate id-space from frames)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_name}::transcript::{segment_id}"))


def to_dbfs(x: float, floor: float = -120.0) -> float:
    return floor if x <= 0 else max(floor, 20.0 * float(np.log10(x)))


# ------------------------------------------------------------ WAV streaming
_DTYPES = {1: (np.uint8, 128.0, 128.0), 2: (np.int16, 0.0, 32768.0), 4: (np.int32, 0.0, 2147483648.0)}


def _to_float(raw: bytes, sampwidth: int, channels: int) -> np.ndarray:
    """PCM bytes -> float32 mono in [-1, 1]."""
    if sampwidth not in _DTYPES:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")
    dtype, offset, scale = _DTYPES[sampwidth]
    arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    arr = (arr - offset) / scale
    if channels > 1:
        usable = (arr.size // channels) * channels
        arr = arr[:usable].reshape(-1, channels).mean(axis=1)
    return arr


def wav_info(path) -> Tuple[int, int, int, int]:
    """(sample_rate, channels, sample_width_bytes, n_frames). Raises wave.Error on bad files."""
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()


def iter_wav_blocks(path, block_frames: int) -> Iterator[np.ndarray]:
    """Stream a WAV as mono float32 blocks (memory-safe for long recordings)."""
    with wave.open(str(path), "rb") as w:
        ch, sw = w.getnchannels(), w.getsampwidth()
        while True:
            raw = w.readframes(block_frames)
            if not raw:
                return
            yield _to_float(raw, sw, ch)


def read_wav_chunk(path, start_sec: float, duration_sec: float) -> np.ndarray:
    """Read [start, start+duration) as mono float32."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        start = max(0, int(round(start_sec * sr)))
        w.setpos(min(start, w.getnframes()))
        raw = w.readframes(int(round(duration_sec * sr)))
        return _to_float(raw, w.getsampwidth(), w.getnchannels())


@dataclass
class WavScan:
    num_samples: int
    peak: float
    sum_sq: float
    clipped: int
    window_rms: np.ndarray      # RMS per `window_sec` window (mono mix)
    window_sec: float


def scan_wav(path, window_sec: float = 0.03, clip_level: float = 0.999) -> WavScan:
    """One streaming pass: peak, energy, clipping count and a per-window RMS profile."""
    sr, _ch, _sw, _n = wav_info(path)
    win = max(1, int(round(window_sec * sr)))
    block = win * max(1, (sr * 30) // win)       # ~30 s blocks, window-aligned
    peak = 0.0
    sum_sq = 0.0
    clipped = 0
    n = 0
    rms_parts = []
    for blk in iter_wav_blocks(path, block):
        if blk.size == 0:
            continue
        a = np.abs(blk)
        peak = max(peak, float(a.max()))
        clipped += int((a >= clip_level).sum())
        sum_sq += float(np.square(blk, dtype=np.float64).sum())
        n += blk.size
        full = (blk.size // win) * win
        if full:
            rms_parts.append(np.sqrt(np.square(blk[:full]).reshape(-1, win).mean(axis=1)))
        if blk.size > full:
            rms_parts.append(np.sqrt(np.square(blk[full:]).mean(keepdims=True)))
    rms = np.concatenate(rms_parts).astype(np.float32) if rms_parts else np.empty(0, dtype=np.float32)
    return WavScan(n, peak, sum_sq, clipped, rms, window_sec)


def write_wav_pcm16(path, frames_iter: Iterator[np.ndarray], sample_rate: int, channels: int = 1) -> int:
    """Write float32 mono blocks as PCM16 WAV (atomic). Returns frames written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    total = 0
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        for blk in frames_iter:
            pcm = (np.clip(blk, -1.0, 1.0) * 32767.0).astype(np.int16)
            w.writeframes(pcm.tobytes())
            total += pcm.size
    os.replace(tmp, path)
    return total
