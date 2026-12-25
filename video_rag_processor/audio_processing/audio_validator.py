"""Validate extracted WAV audio and compute level statistics."""
import wave
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import AudioProcessingConfig
from .exceptions import AudioValidationError, SilentAudioError
from .utils import scan_wav, setup_logger, to_dbfs, wav_info


@dataclass
class AudioStats:
    duration_sec: float
    sample_rate: int
    channels: int
    num_samples: int
    peak_amplitude: float
    peak_dbfs: float
    rms: float
    rms_dbfs: float
    silence_ratio: float            # fraction of windows below silence_threshold_dbfs
    silence_threshold_dbfs: float
    clipping_ratio: float
    is_silent: bool                 # digital silence / below silent_peak_threshold
    is_low_volume: bool
    warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


class AudioValidator:
    def __init__(self, config: Optional[AudioProcessingConfig] = None):
        self.config = config or AudioProcessingConfig()
        self.logger = setup_logger("AudioValidator", self.config.log_level)

    def analyze(self, audio_path) -> AudioStats:
        """Compute statistics. Raises AudioValidationError only if the file cannot be read as WAV."""
        path = Path(audio_path)
        if not path.exists() or not path.is_file():
            raise AudioValidationError(f"Audio file does not exist: {audio_path}")
        c = self.config
        try:
            sr, ch, _sw, header_frames = wav_info(path)
            scan = scan_wav(path, c.silence_window_sec)
        except (wave.Error, EOFError, ValueError) as exc:
            raise AudioValidationError(f"Audio is corrupted or not a PCM WAV: {exc}") from exc

        warnings: List[str] = []
        if scan.num_samples != header_frames:
            warnings.append(f"WAV header declares {header_frames} frames but {scan.num_samples} were readable (truncated?).")
        n = scan.num_samples
        rms = float(np.sqrt(scan.sum_sq / n)) if n else 0.0
        thr = 10 ** (c.silence_threshold_dbfs / 20.0)
        silence_ratio = float((scan.window_rms < thr).mean()) if scan.window_rms.size else 1.0
        is_silent = n == 0 or scan.peak < c.silent_peak_threshold
        is_low = (not is_silent) and scan.peak < c.low_volume_peak_threshold
        if is_low:
            warnings.append(f"Low volume (peak {to_dbfs(scan.peak):.1f} dBFS).")
        if not is_silent and silence_ratio > 0.95:
            warnings.append(f"Audio is {silence_ratio:.0%} silent; transcript may be nearly empty.")
        clip_ratio = scan.clipped / n if n else 0.0
        if clip_ratio > 0.01:
            warnings.append(f"{clip_ratio:.1%} of samples are clipped.")
        return AudioStats(
            duration_sec=round(n / sr, 6) if sr else 0.0, sample_rate=sr, channels=ch, num_samples=n,
            peak_amplitude=round(scan.peak, 6), peak_dbfs=round(to_dbfs(scan.peak), 2),
            rms=round(rms, 6), rms_dbfs=round(to_dbfs(rms), 2),
            silence_ratio=round(silence_ratio, 4), silence_threshold_dbfs=c.silence_threshold_dbfs,
            clipping_ratio=round(clip_ratio, 6), is_silent=is_silent, is_low_volume=is_low, warnings=warnings)

    def validate(self, audio_path) -> AudioStats:
        """analyze() + enforce format/duration/silence rules. Raises on invalid audio."""
        c = self.config
        stats = self.analyze(audio_path)
        if stats.sample_rate != c.sample_rate:
            raise AudioValidationError(f"Sample rate {stats.sample_rate} Hz, expected {c.sample_rate} Hz.")
        if stats.channels != c.channels:
            raise AudioValidationError(f"{stats.channels} channels, expected {c.channels}.")
        if stats.num_samples == 0:
            raise AudioValidationError("Audio contains no samples.")
        if stats.duration_sec < c.min_audio_duration_sec:
            raise AudioValidationError(
                f"Audio too short ({stats.duration_sec:.3f}s < {c.min_audio_duration_sec}s).")
        if stats.is_silent:
            raise SilentAudioError(
                f"Audio is completely silent (peak {stats.peak_dbfs} dBFS); nothing to transcribe.")
        for w in stats.warnings:
            self.logger.warning(w)
        return stats
