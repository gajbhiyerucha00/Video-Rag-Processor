"""FFmpeg-based audio extraction.

Every subprocess call uses an argument list (never `shell=True`, never string
interpolation of file names), so paths with spaces, quotes or `;` are safe.
"""
import json
import subprocess
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

from .config import AudioProcessingConfig
from .exceptions import (AudioExtractionError, FFmpegNotFoundError, InvalidVideoError, NoAudioStreamError)
from .utils import setup_logger, wav_info

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}   # same list as video_processor


def _f(value, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class AudioStreamInfo:
    index: int                      # absolute stream index in the container
    codec_name: Optional[str]
    sample_rate: Optional[int]
    channels: Optional[int]
    duration_sec: Optional[float]
    start_time_sec: float
    language: Optional[str] = None
    is_default: bool = False
    bit_rate: Optional[int] = None


@dataclass
class MediaInfo:
    video_path: str
    format_name: Optional[str]
    container_duration_sec: Optional[float]
    has_video: bool
    video_start_time_sec: float
    audio_streams: List[AudioStreamInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExtractionResult:
    audio_path: str
    source_video: str
    selected_stream: AudioStreamInfo
    num_audio_streams: int
    audio_start_offset_sec: float   # position of audio sample 0 on the VIDEO timeline (can be negative)
    duration_sec: float
    sample_rate: int
    channels: int
    codec: str = "pcm_s16le"
    reused_existing: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class AudioExtractor:
    def __init__(self, config: Optional[AudioProcessingConfig] = None):
        self.config = config or AudioProcessingConfig()
        self.logger = setup_logger("AudioExtractor", self.config.log_level)

    # ---------------------------------------------------------------- subprocess
    def _run(self, args: List[str], timeout: float, what: str) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(args, capture_output=True, timeout=timeout, check=False, shell=False)
        except FileNotFoundError as exc:
            raise FFmpegNotFoundError(
                f"'{args[0]}' was not found. Install FFmpeg and add it to PATH (Windows: `winget install Gyan.FFmpeg`), "
                f"or set AudioProcessingConfig.ffmpeg_path / ffprobe_path.") from exc
        except subprocess.TimeoutExpired as exc:
            raise AudioExtractionError(f"{what} timed out after {timeout:.0f}s.") from exc
        except OSError as exc:
            raise AudioExtractionError(f"Could not run {what}: {exc}") from exc

    # ---------------------------------------------------------------- validation + probing
    @staticmethod
    def validate_video_path(video_path) -> Path:
        path = Path(video_path)
        if not path.exists():
            raise InvalidVideoError(f"Video does not exist: {video_path}")
        if not path.is_file():
            raise InvalidVideoError(f"Not a file: {video_path}")
        if path.stat().st_size == 0:
            raise InvalidVideoError(f"Video file is empty: {video_path}")
        return path

    def inspect(self, video_path) -> MediaInfo:
        """ffprobe the container: audio streams, video start time, durations."""
        path = self.validate_video_path(video_path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            self.logger.warning("Extension '%s' not in %s; trying anyway.", path.suffix, sorted(SUPPORTED_EXTENSIONS))
        cp = self._run([self.config.ffprobe_path, "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(path)],
                       self.config.probe_timeout_sec, "ffprobe")
        if cp.returncode != 0:
            err = cp.stderr.decode("utf-8", "replace").strip()[-400:]
            raise InvalidVideoError(f"ffprobe could not read '{path.name}' (corrupted or unsupported): {err}")
        try:
            data = json.loads(cp.stdout.decode("utf-8", "replace") or "{}")
        except json.JSONDecodeError as exc:
            raise InvalidVideoError(f"ffprobe returned unreadable output for '{path.name}'.") from exc
        streams = data.get("streams") or []
        if not streams:
            raise InvalidVideoError(f"'{path.name}' contains no media streams.")

        fmt = data.get("format", {})
        video_streams = [s for s in streams if s.get("codec_type") == "video"
                         and not (s.get("disposition") or {}).get("attached_pic")]
        audio = []
        for s in streams:
            if s.get("codec_type") != "audio":
                continue
            audio.append(AudioStreamInfo(
                index=int(s["index"]), codec_name=s.get("codec_name"),
                sample_rate=int(s["sample_rate"]) if s.get("sample_rate") else None,
                channels=int(s["channels"]) if s.get("channels") else None,
                duration_sec=_f(s.get("duration")),
                start_time_sec=_f(s.get("start_time"), 0.0),
                language=(s.get("tags") or {}).get("language"),
                is_default=bool((s.get("disposition") or {}).get("default")),
                bit_rate=int(s["bit_rate"]) if s.get("bit_rate") else None))
        return MediaInfo(
            video_path=str(path), format_name=fmt.get("format_name"),
            container_duration_sec=_f(fmt.get("duration")),
            has_video=bool(video_streams),
            video_start_time_sec=_f(video_streams[0].get("start_time"), 0.0) if video_streams else 0.0,
            audio_streams=audio)

    def select_stream(self, info: MediaInfo) -> AudioStreamInfo:
        if not info.audio_streams:
            raise NoAudioStreamError(f"'{Path(info.video_path).name}' has no audio stream.")
        wanted = self.config.audio_stream_index
        if wanted is not None:
            for s in info.audio_streams:
                if s.index == wanted:
                    return s
            raise NoAudioStreamError(
                f"Audio stream index {wanted} not found; available: {[s.index for s in info.audio_streams]}")
        chosen = next((s for s in info.audio_streams if s.is_default), info.audio_streams[0])
        if len(info.audio_streams) > 1:
            self.logger.warning(
                "Video has %d audio streams (%s); using stream %d (%s). Set audio_stream_index to override.",
                len(info.audio_streams),
                ", ".join(f"#{s.index}:{s.language or '?'}" for s in info.audio_streams),
                chosen.index, chosen.language or "unknown language")
        return chosen

    # ---------------------------------------------------------------- extraction
    def extract(self, video_path, output_path, info: Optional[MediaInfo] = None) -> ExtractionResult:
        """Extract one audio stream to WAV (PCM s16le, config.sample_rate, config.channels)."""
        path = self.validate_video_path(video_path)
        info = info or self.inspect(path)
        stream = self.select_stream(info)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # Offset of audio sample 0 relative to the first video frame (the visual
        # pipeline treats the first frame as t=0). Output WAV starts at the first audio sample.
        offset = round(stream.start_time_sec - (info.video_start_time_sec if info.has_video else 0.0), 6)
        if abs(offset) > 0.02:
            self.logger.info("Audio starts %.3fs %s the first video frame; offset preserved in metadata.",
                             abs(offset), "after" if offset > 0 else "before")

        reused = False
        if out.exists() and not self.config.overwrite and self._wav_ok(out):
            self.logger.info("Reusing existing audio: %s", out)
            reused = True
        else:
            tmp = out.with_name(out.stem + ".tmp.wav")
            cmd = [self.config.ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-i", str(path), "-map", f"0:{stream.index}", "-vn", "-sn", "-dn",
                   "-ac", str(self.config.channels), "-ar", str(self.config.sample_rate),
                   "-c:a", "pcm_s16le", "-f", "wav", str(tmp)]
            self.logger.info("Extracting audio stream #%d (%s) from %s", stream.index, stream.codec_name, path.name)
            cp = self._run(cmd, self.config.extraction_timeout_sec, "ffmpeg audio extraction")
            if cp.returncode != 0 or not tmp.exists():
                tmp.unlink(missing_ok=True)
                err = cp.stderr.decode("utf-8", "replace").strip()[-500:]
                raise AudioExtractionError(f"ffmpeg failed (exit {cp.returncode}) on '{path.name}': {err}")
            tmp.replace(out)

        try:
            sr, ch, _sw, n = wav_info(out)
        except Exception as exc:  # wave.Error, EOFError ...
            raise AudioExtractionError(f"Extracted file is not a readable WAV: {exc}") from exc
        return ExtractionResult(
            audio_path=str(out), source_video=str(path), selected_stream=stream,
            num_audio_streams=len(info.audio_streams), audio_start_offset_sec=offset,
            duration_sec=round(n / sr, 6) if sr else 0.0, sample_rate=sr, channels=ch, reused_existing=reused)

    @staticmethod
    def _wav_ok(p: Path) -> bool:
        try:
            wav_info(p)
            return True
        except Exception:
            return False
