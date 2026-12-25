"""Test helpers: tiny ffmpeg-generated media + fake (mock) Whisper / Sentence-Transformers models."""
import hashlib
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def ffmpeg(*args: str) -> None:
    cp = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                        capture_output=True)
    if cp.returncode != 0:
        raise RuntimeError(cp.stderr.decode())


def make_video(path: Path, duration: float = 3.0, audio: str = "sine", amp: float = 1.0,
               audio_offset: Optional[float] = None, two_audio: bool = False) -> Path:
    """audio: 'sine' | 'silent' | 'none'. Video is a 10 fps test pattern."""
    args = ["-f", "lavfi", "-i", f"testsrc=duration={duration}:size=160x120:rate=10"]
    maps = ["-map", "0:v"]
    if audio != "none":
        src = (f"anullsrc=r=16000:cl=mono" if audio == "silent"
               else f"sine=frequency=440:duration={duration}:sample_rate=16000,volume={amp}")
        if audio_offset:
            args += ["-itsoffset", str(audio_offset)]
        args += ["-f", "lavfi", "-t", str(duration), "-i", src]
        maps += ["-map", "1:a"]
        if two_audio:
            args += ["-f", "lavfi", "-t", str(duration), "-i", f"sine=frequency=880:duration={duration}"]
            maps += ["-map", "2:a"]
    ffmpeg(*args, *maps, "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(path))
    return path


def write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def tone(duration: float, amp: float = 0.5, sr: int = 16000, freq: float = 300.0) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class FakeWhisperModel:
    """Mimics whisper.Whisper.transcribe(). `script(chunk_start, chunk_end)` returns the segments
    (relative to the chunk) the 'model' would hear. The chunk's absolute start is decoded from a
    linear ramp encoded in the audio (see ramp_wav) so the real chunk-slicing code is exercised."""

    def __init__(self, truth: List[dict], total: float, language: str = "en", fail_on_call: Optional[int] = None):
        self.truth, self.total, self.language = truth, total, language
        self.calls: List[dict] = []
        self.fail_on_call = fail_on_call

    def transcribe(self, audio, **kwargs):
        self.calls.append({"n": len(audio), **kwargs})
        if self.fail_on_call is not None and len(self.calls) - 1 == self.fail_on_call:
            raise RuntimeError("simulated whisper crash")
        start = round(float(audio[0]) * 2 * self.total * 2) / 2     # ramp: amplitude = 0.5 * t / total
        end = start + len(audio) / 16000
        segs = []
        for t in self.truth:
            if t["start"] >= start - 1e-6 and t["end"] <= end + 1e-6:       # fully inside this chunk
                s = {"id": len(segs), "start": t["start"] - start, "end": t["end"] - start, "text": t["text"],
                     "avg_logprob": -0.2, "no_speech_prob": 0.01}
                if kwargs.get("word_timestamps"):
                    words = t["text"].split()
                    step = (t["end"] - t["start"]) / len(words)
                    s["words"] = [{"word": " " + w, "start": t["start"] - start + i * step,
                                   "end": t["start"] - start + (i + 1) * step, "probability": 0.9}
                                  for i, w in enumerate(words)]
                segs.append(s)
        return {"language": self.language, "text": " ".join(s["text"] for s in segs), "segments": segs}


def ramp_wav(path: Path, duration: float) -> Path:
    t = np.arange(int(duration * 16000)) / 16000
    return write_wav(path, (0.5 * t / duration).astype(np.float32))


class FakeSTModel:
    """Deterministic bag-of-hashed-words 'sentence embedder' (dim 32) so similarity is meaningful."""
    DIM = 32

    def __init__(self, fail_on: Optional[str] = None):
        self.calls = 0
        self.fail_on = fail_on

    def get_sentence_embedding_dimension(self):
        return self.DIM

    def encode(self, texts, **kwargs):
        self.calls += 1
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            if self.fail_on and self.fail_on in t:
                raise RuntimeError("simulated embedding failure")
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
        return out