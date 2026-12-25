"""Audio preprocessing: gain for low-volume audio and optional edge-silence trimming.

* The extracted WAV is NEVER modified; results go to a separate file (and only if something changed).
* Trimming only removes leading/trailing silence (with padding). Internal pauses are untouched.
* `time_offset_sec` reports how far the processed file's t=0 sits after the extracted file's t=0,
  so timestamps can be mapped back exactly (video_time = audio_time + audio_start_offset + trim_offset).
"""
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import numpy as np

from .audio_validator import AudioStats
from .config import AudioProcessingConfig
from .exceptions import AudioPreprocessingError
from .utils import scan_wav, setup_logger, wav_info, write_wav_pcm16
import wave


@dataclass
class PreprocessResult:
    input_path: str
    output_path: str                # == input_path when nothing was changed
    modified: bool
    gain_db: float
    trimmed_start_sec: float
    trimmed_end_sec: float
    trim_offset_sec: float          # == trimmed_start_sec
    input_duration_sec: float
    output_duration_sec: float
    notes: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


class AudioPreprocessor:
    def __init__(self, config: Optional[AudioProcessingConfig] = None):
        self.config = config or AudioProcessingConfig()
        self.logger = setup_logger("AudioPreprocessor", self.config.log_level)

    def process(self, input_path, output_path, stats: Optional[AudioStats] = None) -> PreprocessResult:
        c = self.config
        inp, out = Path(input_path), Path(output_path)
        if inp.resolve() == out.resolve():
            raise AudioPreprocessingError("Output path must differ from the input path (originals are never modified).")
        try:
            sr, _ch, _sw, n_frames = wav_info(inp)
            scan = scan_wav(inp, c.silence_window_sec)
        except (wave.Error, EOFError, ValueError) as exc:
            raise AudioPreprocessingError(f"Cannot read audio for preprocessing: {exc}") from exc
        duration = n_frames / sr
        notes: List[str] = []

        # ---- gain for low-volume audio
        gain_db = 0.0
        if c.normalize_low_volume and 0 < scan.peak < c.low_volume_peak_threshold:
            wanted = c.target_peak_dbfs - 20 * math.log10(scan.peak)
            gain_db = float(min(c.max_gain_db, max(0.0, wanted)))
            notes.append(f"Applied +{gain_db:.1f} dB gain (peak {20 * math.log10(scan.peak):.1f} dBFS).")
        gain = 10 ** (gain_db / 20.0)

        # ---- leading / trailing silence (decided on the *gained* signal)
        start_sec, end_sec = 0.0, duration
        if c.trim_silence and scan.window_rms.size:
            thr = 10 ** (c.trim_threshold_dbfs / 20.0)
            active = np.nonzero(scan.window_rms * gain > thr)[0]
            if active.size == 0:
                notes.append("No active speech windows found; trimming skipped.")
            else:
                w = c.silence_window_sec
                new_start = max(0.0, active[0] * w - c.trim_padding_sec)
                new_end = min(duration, (active[-1] + 1) * w + c.trim_padding_sec)
                if new_start >= c.trim_min_removed_sec:
                    start_sec = new_start
                if duration - new_end >= c.trim_min_removed_sec:
                    end_sec = new_end
                if end_sec - start_sec < c.min_audio_duration_sec:
                    start_sec, end_sec = 0.0, duration
                if start_sec > 0 or end_sec < duration:
                    notes.append(f"Trimmed {start_sec:.2f}s from start and {duration - end_sec:.2f}s from end.")

        modified = gain_db > 0 or start_sec > 0 or end_sec < duration
        if not modified:
            return PreprocessResult(str(inp), str(inp), False, 0.0, 0.0, 0.0, 0.0,
                                    round(duration, 6), round(duration, 6), notes or ["No preprocessing needed."])

        first = int(round(start_sec * sr))
        last = min(n_frames, int(round(end_sec * sr)))
        try:
            written = write_wav_pcm16(out, self._blocks(inp, first, last, gain, sr), sr, 1)
        except Exception as exc:
            raise AudioPreprocessingError(f"Failed writing preprocessed audio: {exc}") from exc
        for note in notes:
            self.logger.info(note)
        return PreprocessResult(
            str(inp), str(out), True, round(gain_db, 3), round(start_sec, 6), round(duration - end_sec, 6),
            round(start_sec, 6), round(duration, 6), round(written / sr, 6), notes)

    @staticmethod
    def _blocks(path: Path, first: int, last: int, gain: float, sr: int):
        from .utils import _to_float
        with wave.open(str(path), "rb") as w:
            ch, sw = w.getnchannels(), w.getsampwidth()
            w.setpos(first)
            remaining = last - first
            step = sr * 30
            while remaining > 0:
                raw = w.readframes(min(step, remaining))
                if not raw:
                    break
                blk = _to_float(raw, sw, ch)
                remaining -= blk.size
                yield blk * gain
