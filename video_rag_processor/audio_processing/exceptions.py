"""Exception hierarchy for the audio-processing module."""
from typing import Optional


class AudioProcessingError(Exception):
    """Base class for every error raised by this package."""


class FFmpegNotFoundError(AudioProcessingError):
    """ffmpeg / ffprobe executable could not be found."""


class InvalidVideoError(AudioProcessingError):
    """Video path is missing, not a file, empty, or ffprobe cannot read it."""


class NoAudioStreamError(AudioProcessingError):
    """The video container has no audio stream."""


class AudioExtractionError(AudioProcessingError):
    """ffmpeg failed (or timed out) while extracting audio."""


class AudioValidationError(AudioProcessingError):
    """Extracted audio is missing, corrupted, too short or has the wrong format."""


class SilentAudioError(AudioValidationError):
    """Audio is completely silent, so there is nothing to transcribe."""


class AudioPreprocessingError(AudioProcessingError):
    """Gain / trimming step failed."""


class TranscriptionError(AudioProcessingError):
    """Whisper failed to load or to transcribe a chunk."""


class TranscriptValidationError(AudioProcessingError):
    """Transcript contains invalid timestamps / ordering (strict mode)."""


class SegmentationError(AudioProcessingError):
    """Transcript segmentation failed."""


class EmbeddingError(AudioProcessingError):
    """Text embedding failed or produced invalid vectors."""


class PipelineStageError(AudioProcessingError):
    """A pipeline stage failed. Carries the stage name."""

    def __init__(self, stage: str, message: str, cause: Optional[BaseException] = None):
        super().__init__(f"[{stage}] {message}")
        self.stage = stage
        self.cause = cause
