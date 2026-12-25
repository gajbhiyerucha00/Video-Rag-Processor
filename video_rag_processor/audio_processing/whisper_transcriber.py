"""Local OpenAI-Whisper transcription (no API key) with chunking for long audio.

Timestamps
----------
Whisper reports times relative to the audio it was given. This class converts them to the
**video timeline**:  video_time = chunk_start + whisper_time + time_offset_sec, where
`time_offset_sec` = audio start offset in the container + any silence trimmed by preprocessing.
Each output segment also keeps `audio_start` / `audio_end` (position inside the audio file given
to `transcribe`) so nothing is lost.

Chunk boundaries
----------------
Chunks overlap by `chunk_overlap_sec`. The cut point between consecutive chunks is the middle of
their overlap; a segment belongs to the chunk whose region contains the segment's *midpoint*.
Every midpoint lies in exactly one region, so no segment is duplicated or dropped.
(A segment straddling a cut is kept whole from one chunk; the other chunk's copy is discarded.)
"""
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import AudioProcessingConfig
from .exceptions import TranscriptionError
from .utils import (get_package_version, read_wav_chunk, resolve_device, setup_logger, wav_info)

SAMPLE_RATE = 16000     # Whisper's native rate; the extractor produces 16 kHz by default
# Optional per-segment fields copied verbatim from Whisper when present (never invented):
_PASSTHROUGH = ("avg_logprob", "no_speech_prob", "compression_ratio", "temperature")


class WhisperTranscriber:
    def __init__(self, config: Optional[AudioProcessingConfig] = None, model: Any = None):
        """`model` can be injected (tests / reuse); otherwise it is loaded lazily on first use and reused."""
        self.config = config or AudioProcessingConfig()
        self.config.validate()
        self.logger = setup_logger("WhisperTranscriber", self.config.log_level)
        self._model = model
        self.device = resolve_device(self.config.device) if model is None else (
            self.config.device if self.config.device != "auto" else "cpu")
        self.fp16 = self._resolve_fp16()

    # ------------------------------------------------------------------ model
    def _resolve_fp16(self) -> bool:
        want = self.config.fp16
        on_cuda = str(self.device).startswith("cuda")
        if want is None:
            return on_cuda
        if want and not on_cuda:
            self.logger.warning("fp16 requested but device is '%s'; using fp32.", self.device)
            return False
        return bool(want)

    @property
    def model(self):
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise TranscriptionError("openai-whisper is not installed. Run: pip install openai-whisper") from exc
            self.logger.info("Loading Whisper '%s' on %s (fp16=%s) ...", self.config.whisper_model, self.device, self.fp16)
            try:
                self._model = whisper.load_model(self.config.whisper_model, device=self.device,
                                                 download_root=self.config.whisper_download_root)
            except Exception as exc:
                raise TranscriptionError(f"Failed to load Whisper model '{self.config.whisper_model}': {exc}") from exc
        return self._model

    # ------------------------------------------------------------------ public
    def transcribe(self, audio_path, time_offset_sec: float = 0.0) -> Dict[str, Any]:
        """Transcribe a 16 kHz mono WAV. Returns the raw transcript dict (video-timeline timestamps)."""
        c = self.config
        path = Path(audio_path)
        if not path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")
        try:
            sr, _ch, _sw, n_frames = wav_info(path)
        except Exception as exc:
            raise TranscriptionError(f"Cannot read audio '{path.name}': {exc}") from exc
        if sr != SAMPLE_RATE:
            raise TranscriptionError(f"Whisper needs {SAMPLE_RATE} Hz audio, got {sr} Hz.")
        duration = n_frames / sr
        start = time.time()

        chunks = self._plan_chunks(duration)
        language = self._normalize_language(c.language)
        language_detected = language is None
        results: List[Tuple[int, float, List[dict]]] = []
        for i, (cs, ce) in enumerate(chunks):
            audio = read_wav_chunk(path, cs, ce - cs)
            if audio.size == 0:
                continue
            self.logger.info("Transcribing chunk %d/%d (%.1fs-%.1fs)...", i + 1, len(chunks), cs, ce)
            try:
                out = self._run_model(audio, language)
            except TranscriptionError:
                raise
            except Exception as exc:
                raise TranscriptionError(f"Whisper failed on chunk {i + 1}/{len(chunks)} "
                                         f"({cs:.1f}-{ce:.1f}s): {exc}") from exc
            if language is None:           # detect once on the first chunk, reuse for the rest
                language = out.get("language") or None
            results.append((i, cs, self._convert_segments(out.get("segments") or [], cs, time_offset_sec)))

        segments = self._merge_chunks(results, chunks)
        for new_id, seg in enumerate(segments):
            seg["id"] = new_id
        return {
            "model": c.whisper_model, "task": c.task, "device": str(self.device), "fp16": self.fp16,
            "language": language, "language_detected": language_detected and language is not None,
            "word_timestamps": c.word_timestamps,
            "audio_duration_sec": round(duration, 6), "time_offset_sec": round(float(time_offset_sec), 6),
            "chunking": {"enabled": len(chunks) > 1, "num_chunks": len(chunks),
                         "chunk_duration_sec": c.chunk_duration_sec if len(chunks) > 1 else None,
                         "chunk_overlap_sec": c.chunk_overlap_sec if len(chunks) > 1 else None},
            "timestamp_reference": "video timeline: audio_time + time_offset_sec",
            "library_versions": {"openai-whisper": get_package_version("openai-whisper"),
                                 "torch": get_package_version("torch")},
            "processing_time_sec": round(time.time() - start, 3),
            "status": "ok" if segments else "empty",
            "text": " ".join(s["text"].strip() for s in segments if s["text"].strip()),
            "segments": segments,
        }

    # ------------------------------------------------------------------ internals
    def _run_model(self, audio: np.ndarray, language: Optional[str]) -> dict:
        c = self.config
        kwargs = dict(task=c.task, fp16=self.fp16, word_timestamps=c.word_timestamps,
                      temperature=c.temperature, condition_on_previous_text=c.condition_on_previous_text,
                      verbose=None)
        if language:
            kwargs["language"] = language
        if c.initial_prompt:
            kwargs["initial_prompt"] = c.initial_prompt
        return self.model.transcribe(audio.astype(np.float32, copy=False), **kwargs)

    def _plan_chunks(self, duration: float) -> List[Tuple[float, float]]:
        c = self.config
        if duration <= 0:
            return []
        if c.chunk_duration_sec <= 0 or duration <= c.chunk_duration_sec:
            return [(0.0, duration)]
        step = c.chunk_duration_sec - c.chunk_overlap_sec
        chunks, s = [], 0.0
        while True:
            e = min(s + c.chunk_duration_sec, duration)
            chunks.append((s, e))
            if e >= duration:
                break
            s += step
        # If the last chunk only adds < 1 s of new audio, extend the previous chunk instead.
        if len(chunks) > 1 and duration - chunks[-2][1] < 1.0:
            chunks.pop()
            chunks[-1] = (chunks[-1][0], duration)
        return chunks

    @staticmethod
    def _convert_segments(raw_segments: List[dict], chunk_start: float, offset: float) -> List[dict]:
        out = []
        for s in raw_segments:
            try:
                a, b = float(s["start"]), float(s["end"])
            except (KeyError, TypeError, ValueError):
                continue          # malformed segment from the model: skip rather than invent times
            seg: Dict[str, Any] = {
                "id": s.get("id"),
                "start": round(chunk_start + a + offset, 3), "end": round(chunk_start + b + offset, 3),
                "audio_start": round(chunk_start + a, 3), "audio_end": round(chunk_start + b, 3),
                "text": s.get("text", ""),
            }
            for k in _PASSTHROUGH:
                if s.get(k) is not None:
                    seg[k] = s[k]
            if s.get("words"):
                seg["words"] = [{**{k: w[k] for k in ("word", "probability") if k in w},
                                 "start": round(chunk_start + float(w["start"]) + offset, 3),
                                 "end": round(chunk_start + float(w["end"]) + offset, 3)}
                                for w in s["words"] if "start" in w and "end" in w]
            out.append(seg)
        return out

    def _merge_chunks(self, results: List[Tuple[int, float, List[dict]]], chunks: List[Tuple[float, float]]) -> List[dict]:
        """Keep each segment only in the chunk region that contains its midpoint (see module docstring)."""
        if len(results) <= 1:
            return sorted((s for _, _, segs in results for s in segs), key=lambda s: (s["audio_start"], s["audio_end"]))
        cuts = [(chunks[k + 1][0] + chunks[k][1]) / 2.0 for k in range(len(chunks) - 1)]  # middle of each overlap
        merged: List[dict] = []
        for i, _cs, segs in results:
            lo = cuts[i - 1] if i > 0 else -math.inf
            hi = cuts[i] if i < len(cuts) else math.inf
            for s in segs:
                mid = (s["audio_start"] + s["audio_end"]) / 2.0
                if lo <= mid < hi:
                    merged.append(s)
        merged.sort(key=lambda s: (s["audio_start"], s["audio_end"]))
        return merged

    def _normalize_language(self, language: Optional[str]) -> Optional[str]:
        if not language or str(language).lower() == "auto":
            return None
        lang = str(language).strip().lower()
        try:
            from whisper.tokenizer import LANGUAGES, TO_LANGUAGE_CODE
        except ImportError:
            return lang
        if lang in LANGUAGES:
            return lang
        if lang in TO_LANGUAGE_CODE:
            return TO_LANGUAGE_CODE[lang]
        raise TranscriptionError(f"Unsupported Whisper language {language!r}.")
